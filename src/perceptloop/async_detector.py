"""One detector worker, one retained input and no waiting inference queue."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

from .core import Detection, Detector, Frame, Image
from .inference import detect_region, supplement
from .memory import ObjectMemory
from .scheduling import Load
from .tracking import Box, Tracker


@dataclass(frozen=True)
class Completion:
    frame: int
    source_s: float
    inference_ms: float
    delivery_ms: float
    detections: int
    stale: bool
    dispatch_ms: float
    primary_ms: float
    crop_ms: float | None
    collection_ms: float
    crop_veto: bool
    crop_reserve_ms: float | None
    between_frames: bool = False
    applied_ms: float | None = None
    output_ms: float | None = None


@dataclass(frozen=True)
class Execution:
    detections: list[Detection]
    start: float
    primary_end: float
    end: float
    veto: bool
    reserve_ms: float | None


def upper_cost(samples: deque[float]) -> float:
    """Nearest-rank p80 of a small bounded history."""
    return sorted(samples)[(4 * len(samples) - 1) // 5] if samples else 0.0


@dataclass(frozen=True)
class Pending:
    frame: Frame
    t: float
    roi: Box | None
    snapshot: Tracker
    future: Future[Execution]
    requested_crop: bool


def execute(
    detector: Detector,
    frame: Frame,
    roi: Box | None,
    recovery: Box | None,
    require_interior: bool,
    budget: tuple[int, float, float] | None,
) -> Execution:
    start = perf_counter()
    detections = detect_region(detector, frame.image, roi)
    primary_end = perf_counter()
    reserve = None
    if roi is None and recovery is not None:
        if budget is not None:
            deadline, crop, pickup = budget
            reserve = (crop or 1000 * (primary_end - start)) + pickup
            if 1000 * (primary_end - frame.ready) + reserve >= deadline:
                return Execution(detections, start, primary_end, primary_end, True, reserve)
        detections = supplement(
            detector, frame.image, detections, recovery, require_interior=require_interior
        )
        return Execution(detections, start, primary_end, perf_counter(), False, reserve)
    return Execution(detections, start, primary_end, primary_end, False, None)


def infer(
    detector: Detector,
    frame: Frame,
    roi: Box | None,
    recovery: Box | None = None,
    require_interior: bool = False,
) -> tuple[list[Detection], float]:
    result = execute(detector, frame, roi, recovery, require_interior, None)
    return result.detections, 1000 * (result.end - result.start)


class AsyncDetector:
    def __init__(
        self,
        detector: Detector,
        deadline_ms: int,
        *,
        require_interior: bool = False,
        deadline_aware: bool = False,
    ):
        self.deadline_aware = deadline_aware
        self.primary: deque[float] = deque(maxlen=32)
        self.crops: deque[float] = deque(maxlen=32)
        self.pickup: deque[float] = deque(maxlen=32)
        self.primary_budget_ms = 0.0
        self.since_crop = 0
        self.require_interior = require_interior
        self.detector = detector
        self.deadline_ms = deadline_ms
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="perceptloop")
        self.pending: Pending | None = None
        self.stale = 0
        self.delays: deque[float] = deque(maxlen=4096)

    def warmup(self, image: Image, count: int) -> None:
        """Finish each untimed pass on the inference thread before capture starts."""
        if self.pending is not None:
            raise RuntimeError("Cannot warm up during inference")
        for _ in range(count):
            self.pool.submit(self.detector.predict, image).result()

    def submit(
        self, frame: Frame, t: float, roi: Box | None, tracker: Tracker, recovery: Box | None = None
    ) -> None:
        if self.pending is not None:
            raise RuntimeError("Only one detector request may be outstanding")
        snapshot = tracker.fork()
        budget = (
            (self.deadline_ms, upper_cost(self.crops), upper_cost(self.pickup))
            if self.deadline_aware
            else None
        )
        future = self.pool.submit(
            execute, self.detector, frame, roi, recovery, self.require_interior, budget
        )
        self.pending = Pending(
            frame, t, roi, snapshot, future, roi is None and recovery is not None
        )

    def poll(
        self,
        tracker: Tracker,
        memory: ObjectMemory | None,
        now_s: float,
        *,
        drain: bool = False,
        load: Load | None = None,
    ) -> tuple[Tracker, Completion | None]:
        job = self.pending
        if job is None or (not drain and not job.future.done()):
            return tracker, None
        result = job.future.result()
        collected = perf_counter()
        detections = result.detections
        self.pending = None
        delay = 1000 * (collected - job.frame.ready)
        ms = 1000 * (result.end - result.start)
        dispatch = 1000 * (result.start - job.frame.ready)
        primary = 1000 * (result.primary_end - result.start)
        pickup = 1000 * (collected - result.end)
        crop = (
            1000 * (result.end - result.primary_end)
            if job.requested_crop and not result.veto
            else None
        )
        if self.deadline_aware:
            self.primary.append(primary)
            if crop is not None:
                self.crops.append(crop)
                self.since_crop = 0
            else:
                self.since_crop += 1
                if self.since_crop >= 32:
                    self.crops.clear()
            self.pickup.append(pickup)
            self.primary_budget_ms = upper_cost(self.primary) + upper_cost(self.pickup)
        self.delays.append(delay)
        # A six-frame gap at 30 Hz can round to 200.00000000000284 ms.
        # Allow one nanosecond for floating point subtraction on either clock.
        stale = max(delay, 1000 * (now_s - job.t)) > self.deadline_ms + 1e-6
        if stale:
            self.stale += 1
        else:
            # There are only prediction steps between submission and delivery.
            tracker = job.snapshot
            observed = tracker.update(job.t, detections, job.roi)
            if memory:
                memory.update(
                    job.t,
                    job.frame.image,
                    observed,
                    True,
                    roi=job.roi,
                    detections=detections,
                    load=load,
                )
        return tracker, Completion(
            job.frame.index,
            job.t,
            ms,
            delay,
            len(detections),
            stale,
            dispatch,
            primary,
            crop,
            pickup,
            result.veto,
            result.reserve_ms,
        )

    def close(self) -> None:
        self.pool.shutdown(wait=True)
