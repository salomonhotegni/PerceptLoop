import json
import logging
import sys
from collections import Counter, deque
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time
from typing import TextIO
from zlib import crc32

import cv2
import numpy as np

from .async_detector import AsyncDetector, Completion, infer
from .camera import Camera
from .core import Detection, Detector, Image, Settings
from .episodes import Episodes
from .memory import ObjectMemory
from .monitoring import Resources
from .narration import Narrator
from .recovery import RecoveryPlanner
from .scheduling import Load, Scheduler
from .streaming import OfflineFrames, Stream
from .tracking import Track, Tracker
from .views import Looks

# OpenCV uses BGR. Keep detector vocabulary separate from display annotations.
_CLASS_COLORS = {
    "monitor": (128, 222, 74),
    "cup": (250, 165, 96),
    "keyboard": (36, 191, 251),
    "phone": (252, 132, 192),
    "person": (113, 113, 253),
    "laptop": (212, 212, 45),
    "mouse": (60, 146, 251),
    "bottle": (182, 114, 244),
    "chair": (248, 180, 165),
}
_ALIASES = {"tv": "monitor", "tvmonitor": "monitor", "cell phone": "phone", "mobile phone": "phone"}
# Codecs available in the opencv-python wheels. MJPG and mp4v keep up with paced video;
# VP8 plays in browsers but encodes slowly enough to cause capture drops.
RECORD_CODECS = {".webm": "VP80", ".mp4": "mp4v", ".avi": "MJPG"}


def check_record(path: Path) -> None:
    if path.suffix.lower() not in RECORD_CODECS:
        raise ValueError(f"--record needs one of {', '.join(RECORD_CODECS)}: {path}")
    if path.exists():
        raise ValueError(f"Recording already exists: {path}")


@lru_cache(maxsize=256)
def class_color(label: str) -> tuple[int, int, int]:
    key = " ".join(label.casefold().split())
    key = _ALIASES.get(key, key)
    if key in _CLASS_COLORS:
        return _CLASS_COLORS[key]
    # Stable across processes, even for custom detector labels.
    hue = crc32(key.encode()) % 180
    pixel = np.array([[[hue, 145, 255]]], dtype=np.uint8)
    b, g, r = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw(
    image: Image,
    detections: Sequence[Detection | Track],
    status: str,
    links: dict[int, int] | None = None,
) -> None:
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for det in detections:
        x, y, r, b = det.box
        color = class_color(det.label)
        cv2.rectangle(image, (x, y), (r, b), color, 2)
        if isinstance(det, Track):
            prefix = f"O{links[det.id]} " if links and det.id in links else ""
            state = "obs" if det.observed else "pred last"
            text = f"{prefix}#{det.id} {det.label} {state} {det.last_confidence:.0%}"
        else:
            text = f"{det.label} {det.confidence:.0%}"
        (tw, th), base = cv2.getTextSize(text, font, 0.52, 1)
        tag_h = th + base + 8
        left = max(0, min(x, width - tw - 12))
        top = y - tag_h if y >= tag_h + 26 else max(y, 26)
        top = max(0, min(top, height - tag_h))
        cv2.rectangle(image, (left, top), (left + tw + 11, top + tag_h - 1), color, -1)
        cv2.putText(image, text, (left + 6, top + th + 4), font, 0.52, (28, 20, 12), 1, cv2.LINE_AA)
    cv2.putText(image, status, (8, 20), 0, 0.48, (0, 220, 255), 1, cv2.LINE_AA)


def run(
    source: str | OfflineFrames,
    cfg: Settings,
    detector: Detector,
    *,
    offline: bool = False,
    headless: bool = False,
    limit: int = 0,
    camera: int = 0,
    warmup: int = 0,
    warmup_preview: bool = False,
    trace: Path | None = None,
    db: Path | None = None,
    scheduler: Scheduler | None = None,
    record: Path | None = None,
    narrate: str | Path | None = None,
) -> dict[str, object]:
    """Process a source. narrate is "-" for stderr or a new text file for event lines."""
    if record is not None:
        check_record(record)
    if warmup < 0:
        raise ValueError("warmup cannot be negative")
    if warmup_preview and (not warmup or not isinstance(source, str) or source == "webcam"):
        raise ValueError("Preview warmup requires a local video file and positive warmup count")
    if cfg.async_inference and offline:
        raise ValueError("Asynchronous inference requires live input or benchmark --paced")
    scheduler = scheduler or Scheduler(cfg)
    with ExitStack() as stack:
        memory = None
        if cfg.appearance in ("hybrid", "adaptive") and not getattr(detector, "hybrid", False):
            raise ValueError("Deep appearance requires an SSDLite detector with features enabled")
        if (
            db is not None
            or cfg.selective_recovery
            or cfg.match_calibration
            or cfg.robust_memory
            or cfg.gallery_size
            or cfg.policy in ("memory", "resource", "learned")
            or cfg.appearance in ("hybrid", "adaptive")
        ):
            store = Episodes(db, create=True)
            stack.callback(store.close)
            store.stream()
            memory = ObjectMemory(store, cfg)
        if cfg.fixed_camera and memory is None:
            raise ValueError("--fixed-camera needs object memory. Add --policy memory or --db")
        output = stack.enter_context(trace.open("x", encoding="utf-8")) if trace else None
        narration = None
        if narrate is not None:
            narration = (
                sys.stderr
                if str(narrate) == "-"
                else stack.enter_context(Path(narrate).open("x", encoding="utf-8"))
            )
        initial_device = detector.device
        if initial_device == "cpu":  # OpenCV's threads would take the cores from the detector.
            stack.callback(cv2.setNumThreads, cv2.getNumThreads())
            cv2.setNumThreads(1)
        worker = (
            AsyncDetector(
                detector,
                cfg.deadline_ms,
                require_interior=cfg.selective_recovery,
                deadline_aware=cfg.deadline_aware,
            )
            if cfg.async_inference
            else None
        )
        if worker:
            stack.callback(worker.close)
        preview_stream = None
        if warmup_preview:
            assert isinstance(source, str)
            preview_stream = Stream(source, cfg, offline, camera)
            stack.callback(preview_stream.close)
            preview_start = perf_counter()
            image = preview_stream.preview()
            preview_ms = (perf_counter() - preview_start) * 1000
        if warmup:
            if preview_stream is None:
                image = np.zeros((cfg.height, cfg.width, 3), np.uint8)
            warmup_start = perf_counter()
            if worker and cfg.deadline_aware:
                worker.warmup(image, warmup)
            else:
                for _ in range(warmup):
                    detector.predict(image)
            warmup_ms = (perf_counter() - warmup_start) * 1000
            del image
        resources = Resources(detector.device == "cuda")
        stack.callback(resources.close)
        if isinstance(source, OfflineFrames):
            if not offline:
                raise ValueError("Image sequences require offline execution")
            stream = source
            stack.callback(stream.close)
        else:
            stream = preview_stream or Stream(source, cfg, offline, camera)
            if preview_stream is None:
                stack.callback(stream.close)
            stream.thread.start()
        result = _process(
            stream,
            cfg,
            detector,
            headless,
            limit,
            output,
            resources,
            memory,
            scheduler,
            worker,
            record,
            narration,
        )
        if memory:
            result.update(
                memory_events=dict(memory.events),
                session=memory.store.session,
                persistent=db is not None,
            )
        if memory and (cache := memory.store.view_cache):
            result["retrieval_cache"] = cache.counters()
        if memory and cfg.robust_memory:
            result["lifecycle"] = memory.lifecycle()
            if cfg.defer_identity:
                result["pending_identities"] = len(memory.waiting)
        result.update(warmup=warmup, initial_device=initial_device)
        if preview_stream is not None:
            result.update(warmup_preview=True, preview_decode_ms=preview_ms, warmup_ms=warmup_ms)
        return result


def _process(
    stream: Stream | OfflineFrames,
    cfg: Settings,
    detector: Detector,
    headless: bool,
    limit: int,
    output: TextIO | None,
    resources: Resources,
    memory: ObjectMemory | None,
    scheduler: Scheduler,
    worker: AsyncDetector | None,
    recording: Path | None = None,
    narration: TextIO | None = None,
) -> dict[str, object]:
    tracker = (
        Tracker(
            max_age=max(1.0, cfg.refresh_ms / 500),
            flow=cfg.flow,
            start_confidence=0.0 if cfg.keep_confidence is None else cfg.confidence,
        )
        if cfg.flow
        or cfg.keep_confidence is not None
        or cfg.tracking
        or cfg.policy != "full"
        or memory
        or worker
        or narration is not None
        else None
    )
    # The flow option has its own estimate, and the detector thread returns older frames. With a
    # fixed camera, an ID belongs to a place, so looks in the tracker did not help.
    moving = memory and memory.views and not (cfg.fixed_camera or cfg.flow or worker)
    camera = Camera() if moving else None
    narrator = (
        Narrator(narration, live=stream.live, settle=cfg.narrate_after)
        if narration is not None
        else None
    )
    if tracker and not stream.live and not 0 < stream.fps <= 1000:
        raise ValueError("Temporal policies require valid file FPS")
    reasons: Counter[str] = Counter()
    processed = inferred = rendered = recorded = objects = 0
    writer: cv2.VideoWriter | None = None
    samples: deque[float] = deque(maxlen=4096)
    times: deque[float] = deque(maxlen=4096)
    telemetry = resources.sample()
    planner = RecoveryPlanner(cfg)
    recovery_reasons: Counter[str] = Counter()
    rerouted = 0
    recovery_calls = roi_calls = overrides = 0
    detector_ms = 0.0
    peak_full_gap = 0.0
    cpu_start = process_time()
    start = last = perf_counter()
    origin = None
    max_gap = 0.0
    drain = None

    crop_vetoes = 0
    pending_reroute = False

    def account(done: Completion) -> None:
        nonlocal detector_ms, objects, recovery_calls, crop_vetoes, rerouted
        if done.crop_veto:
            crop_vetoes += 1
            recovery_calls -= 1
            rerouted -= int(pending_reroute)
            if cfg.selective_recovery:
                planner.credit = min(8, planner.credit + 4)
        scheduler.observe(done.inference_ms)
        times.append(done.inference_ms)
        detector_ms += done.inference_ms
        objects += done.detections
        if done.stale:
            scheduler.last_index = -1
            scheduler.reference = None

    early = 0
    t = 0.0
    completion: Completion | None = None
    submitted_ready = 0.0
    completed_ready = 0.0

    def current_load() -> Load:
        return Load(
            stream.pressure,
            telemetry.get("free_mib") if detector.device == "cuda" else None,
            telemetry.get("gpu_util_pct") if detector.device == "cuda" else None,
        )

    def collect(between: bool = True, drain_job: bool = False) -> None:
        nonlocal tracker, completion, completed_ready, early
        if not worker or not tracker or not worker.pending:
            return
        tracker, done = worker.poll(tracker, memory, t, drain=drain_job, load=current_load())
        if done:
            completed_ready = submitted_ready
            completion = replace(
                done,
                between_frames=between,
                applied_ms=None if done.stale else 1000 * (perf_counter() - completed_ready),
            )
            early += int(between)
            account(done)

    try:
        while not limit or processed < limit:
            completion = None
            if worker and memory:
                memory.last_update_ms = None
                memory.last_events = []
                memory.last_waits = []
            if cfg.event_driven and isinstance(stream, Stream):
                frame = stream.next_frame(collect)
            else:
                frame = stream.next_frame()
            if frame is None:
                drain = completion
                break
            frame_hw = frame.image.shape[:2]
            if origin is None:
                origin = frame.ready
            t = (
                frame.ready - origin
                if stream.live or not 0 < stream.fps <= 1000
                else frame.index / stream.fps
            )
            move = camera.update(frame.image) if camera else None
            if move:
                memory.carry(move)
            pressure = current_load()
            if worker and completion is None:
                collect(False)
            uncertain = tracker.prepare(frame.image, t) if tracker and cfg.flow else False
            motion = tracker.motion if tracker else None
            risk = (
                memory.check(
                    frame.image,
                    tracker.projected_boxes(t)
                    if tracker and cfg.policy in ("resource", "learned")
                    else None,
                )
                if cfg.policy in ("memory", "resource", "learned")
                and memory
                and cfg.ablate != "memory"
                else None
            )
            uncertainty = (
                tracker.uncertainty_at(t)
                if tracker and cfg.policy in ("uncertainty", "resource", "learned")
                else 0.0
            )
            load = replace(
                pressure,
                busy=bool(worker and worker.pending),
                primary_budget_ms=worker.primary_budget_ms if worker else 0.0,
                age_ms=1000 * (perf_counter() - frame.ready) if worker else 0.0,
                flow_uncertain=uncertain,
            )
            decision = scheduler.decide(
                frame.index, t, frame.image, risk, uncertainty=uncertainty, load=load
            )
            peak_full_gap = max(peak_full_gap, decision.full_gap_ms)
            reasons[decision.reason] += 1
            max_gap = max(max_gap, decision.gap_ms)
            detections = None
            ms = None
            recovery = None
            recovery_reason = None
            proposal = None
            if decision.detect:
                if (cfg.recovery or cfg.selective_recovery) and decision.roi is None:
                    recovery, recovery_reason = planner.choose(
                        frame.image, t, tracker, memory, load, decision.cost_ms
                    )
                    proposal = planner.proposal
                    rerouted += int(proposal is not None and proposal != recovery)
                    recovery_reasons[recovery_reason] += 1
                    recovery_calls += int(recovery is not None)
                if worker and tracker:
                    pending_reroute = proposal is not None and proposal != recovery
                    submitted_ready = frame.ready
                    worker.submit(frame, t, decision.roi, tracker, recovery)
                    if cfg.event_driven and isinstance(stream, Stream):
                        signal = stream.activity
                        assert worker.pending and signal
                        worker.pending.future.add_done_callback(lambda _, wake=signal: wake.set())
                else:
                    detections, ms = infer(
                        detector,
                        frame,
                        decision.roi,
                        recovery,
                        require_interior=cfg.selective_recovery,
                    )
                    scheduler.observe(ms)
                    detector_ms += ms
                    times.append(ms)
                    objects += len(detections)
                roi_calls += int(decision.roi is not None)
                overrides += int(
                    decision.reason == "refresh" and decision.gap_ms + 1e-6 < decision.spacing_ms
                )
                inferred += 1
            looks = Looks(frame.image) if camera else None
            tracks = (
                tracker.update(t, detections, decision.roi, move, looks and looks.view)
                if tracker
                else []
            )
            if memory and not worker:
                memory.update(
                    t,
                    frame.image,
                    tracks,
                    decision.detect,
                    roi=decision.roi,
                    detections=detections,
                    load=load,
                    looks=looks,
                )
            if narrator:
                narrator.update(t, tracks, memory.last_events if memory else None)
            processed += 1
            now = perf_counter()
            elapsed = max(now - start, 1e-9)
            status = (
                f"capture {stream.captured / elapsed:.1f} fps | inference {inferred / elapsed:.1f} fps "
                f"| {decision.reason} {round(ms, 1) if ms is not None else '-'} ms | previous e2e {samples[-1] if samples else 0:.1f} ms"
            )
            quit_requested = False
            if not headless or recording is not None:
                display = frame.image.copy() if worker and decision.detect else frame.image
                if decision.roi is not None:
                    x, y, r, b = decision.roi
                    cv2.rectangle(display, (x, y), (r, b), (255, 180, 40), 2)
                draw(
                    display,
                    tracks if tracker else detections or [],
                    status,
                    memory.links if memory else None,
                )
            if recording is not None:
                if writer is None:
                    fps = stream.fps if 0 < stream.fps <= 1000 else 30.0
                    height, width = display.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*RECORD_CODECS[recording.suffix.lower()])
                    writer = cv2.VideoWriter(str(recording), fourcc, fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError(f"Cannot write recording: {recording}")
                writer.write(display)
                recorded += 1
            if not headless:
                cv2.imshow("PerceptLoop", display)
                key = cv2.waitKey(1) & 255
                rendered += 1
                quit_requested = (
                    key in (27, ord("q"))
                    or cv2.getWindowProperty("PerceptLoop", cv2.WND_PROP_VISIBLE) < 1
                )
            finished = perf_counter()
            samples.append((finished - frame.ready) * 1000)
            if completion and not completion.stale:
                completion = replace(completion, output_ms=1000 * (finished - completed_ready))
            stats = None
            if now - last >= 1:
                telemetry = resources.sample()
                stats = telemetry if worker and worker.pending else telemetry | detector.memory()
                logging.info("%s | dropped %d | %s", status, stream.dropped, stats)
                last = now
            if output:
                record = dict(
                    frame=frame.index,
                    source_s=t,
                    elapsed_s=now - start,
                    **asdict(decision),
                    load=asdict(load),
                    recovery_box=recovery,
                    recovery_reason=recovery_reason,
                    recovery_proposal=proposal,
                    memory_signal=risk,
                    flow=asdict(motion) if motion else None,
                    inference_ms=ms,
                    completion=asdict(completion) if completion else None,
                    end_to_end_ms=samples[-1],
                    detections=len(detections) if detections is not None else None,
                    tracks=[
                        asdict(s) | {"object_id": memory.links.get(s.id) if memory else None}
                        for s in tracks
                    ],
                    memory_events=memory.last_events if memory else [],
                    resources=stats,
                    dropped=stream.dropped,
                )
                if memory and cfg.robust_memory:
                    record["memory_update_ms"] = memory.last_update_ms
                    if cfg.defer_identity:
                        record["identity_waits"] = memory.last_waits
                    if stats:
                        record["lifecycle"] = memory.lifecycle()
                        if cache := memory.store.view_cache:
                            record["retrieval_cache"] = cache.counters()
                output.write(json.dumps(record) + "\n")
            if quit_requested:
                break
        if worker and tracker and worker.pending:
            collect(False, drain_job=True)
            drain = completion
    finally:
        end = perf_counter()
        cpu_seconds = process_time() - cpu_start
        captured, dropped = stream.captured, stream.dropped
        if narrator:
            narrator.close()
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()
    resources.sample()
    duration = max(end - start, 1e-9)
    result: dict[str, object] = dict(
        mode="live" if stream.live else "paced" if stream.paced else "offline",
        device=detector.device,
        precision=detector.precision,
        seconds=duration,
        captured=captured,
        dropped=dropped,
        pending=captured - dropped - processed,
        processed=processed,
        processed_fps=processed / duration,
        skipped=processed - inferred,
        detector_skip_fraction=(processed - inferred) / max(1, processed),
        reasons=dict(reasons),
        max_refresh_gap_ms=max_gap,
        max_full_gap_ms=peak_full_gap,
        roi_calls=roi_calls,
        recovery_calls=recovery_calls,
        rerouted_crops=rerouted,
        recovery_reasons=dict(recovery_reasons),
        detector_passes=inferred + recovery_calls,
        full_calls=inferred - roi_calls,
        budget_overrides=overrides,
        detector_ms=detector_ms,
        tracking_enabled=tracker is not None,
        tracks_created=tracker.uid if tracker else 0,
        resources=resources.summary(),
        inference_samples=len(times),
        inferred=inferred,
        rendered=rendered,
        detections=objects,
        capture_fps=captured / duration,
        inference_fps=inferred / duration,
        rendered_fps=rendered / duration,
        recorded=recorded,
        narrated=narrator.lines if narrator else 0,
        latency_samples=len(samples),
        gpu=detector.memory(),
        async_inference=bool(worker),
    )
    if worker:
        result.update(
            process_cpu_seconds=cpu_seconds,
            between_frames=early,
            event_wakeups=stream.wakeups if isinstance(stream, Stream) and cfg.event_driven else 0,
            crop_vetoes=crop_vetoes,
            stale=worker.stale,
            accepted=inferred - worker.stale,
            drained=asdict(drain) if drain else None,
            delivery_p95_ms=float(np.percentile(worker.delays, 95)) if worker.delays else None,
        )
    if samples:
        result["frame_hw"] = list(frame_hw)
        for name, values in (("inference_ms", times), ("end_to_end_ms", samples)):
            result[name] = dict(
                zip(
                    ("p50", "p95", "p99"), np.percentile(values, [50, 95, 99]).tolist(), strict=True
                )
            )
    return result
