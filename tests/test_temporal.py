import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from perceptloop.core import Detection, settings
from perceptloop.inference import MockDetector
from perceptloop.pipeline import run
from perceptloop.scheduling import Scheduler
from perceptloop.tracking import Tracker, iou


def test_synthetic_challenge(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "compare.py"
    output = tmp_path / "challenge"
    reports = json.loads(
        subprocess.check_output([sys.executable, str(script), "--output", str(output)])
    )
    assert reports["full"]["matched"] == 164
    assert reports["fixed-5"]["small_delay_frames"] == 4
    assert reports["motion"]["reasons"]["refresh"] > 0
    assert reports["motion"]["small_delay_frames"] <= 15
    for r in reports.values():
        assert r["inferred"] + r["skipped"] == 120
        assert r["max_refresh_gap_ms"] <= 500.00001
    assert len((output / "truth.jsonl").read_text().splitlines()) == 120


def test_yaml_policy(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text("policy: fixed\ninterval: 9\ntracking: true\nrefresh_ms: 250\n")
    cfg = settings("cpu", p, interval=4)
    assert (cfg.policy, cfg.interval, cfg.tracking, cfg.refresh_ms) == ("fixed", 4, True, 250)


def det(x=0, label="car"):
    return Detection((x, 10, x + 40, 40), label, 0.8)


def test_prediction_without_negative_evidence():
    tracker = Tracker()
    assert not tracker.update(0, [det()])[0].confirmed
    hit = tracker.update(0.1, [det(5)])[0]
    assert hit.confirmed and hit.observed
    pred = tracker.update(0.3, None)[0]
    assert pred.id == hit.id and pred.box[0] > hit.box[0]
    assert pred.sigma_px > hit.sigma_px and pred.misses == 0 and not pred.observed
    assert tracker.update(0.4, [])[0].misses == 1
    assert tracker.update(0.5, None)[0].misses == 1
    assert tracker.update(0.6, [det(30)])[0].id == hit.id
    assert tracker.update(2, None) == []
    assert tracker.update(2.1, [det()])[0].id != hit.id


def test_class_gating_and_assignment():
    tracker = Tracker()
    tracker.update(0, [det(), det(80), det(0, "bus")])
    result = tracker.update(0.05, [det(81), det(2, "bus"), det(3), det(4)])
    assert [(s.id, s.label, s.confirmed) for s in result] == [
        (1, "car", True),
        (2, "car", True),
        (3, "bus", True),
        (4, "car", False),
    ]
    assert len(tracker.update(0.1, [])) == 3
    assert len(tracker.update(0.2, [])) == 3
    assert not tracker.update(0.3, [])
    with pytest.raises(ValueError):
        tracker.update(0.1, None)


def test_track_capacity():
    assert len(Tracker().update(0, [det(i) for i in range(300)])) == 256
    assert iou((0, 0, 1, 1), (1, 1, 2, 2)) == 0


def test_longer_confirmed_miss_limit_keeps_tentative_and_age_rules():
    tracker = Tracker(max_age=0.8, confirmed_miss_limit=6)
    tracker.update(0, [det(), det(80)])
    tracker.update(0.1, [det()])
    for frame in range(2, 7):
        tracks = tracker.update(frame / 10, [])
        assert [(track.id, track.misses) for track in tracks] == [(1, frame - 1)]
    assert tracker.fork().update(0.7, [det()])[0].id == 1
    assert tracker.update(1, None) == []


def test_hidden_track_can_reconnect_without_publishing_stale_boxes():
    tracker = Tracker(confirmed_miss_limit=6, hide_stale=True)
    tracker.update(0, [det()])
    tracker.update(0.1, [det()])
    for frame in range(2, 4):
        assert tracker.update(frame / 10, [])[0].id == 1
    assert tracker.update(0.4, []) == []
    assert tracker.update(0.5, None) == []
    assert tracker.fork().update(0.6, [det()])[0].id == 1


@pytest.mark.parametrize("alternatives, expected", [(False, [1]), (True, [2, 3])])
def test_overlap_recovery_requires_unique_pair(alternatives, expected):
    tracker = Tracker(recover_overlap=True)
    tracker.update(0, [det(0)])
    tracker.update(0.1, [det(20)])
    tracker.update(0.2, [])
    detections = [det(27), det(29)] if alternatives else [det(28)]
    assert [t.id for t in tracker.fork().update(0.3, detections) if t.observed] == expected


@pytest.mark.parametrize(
    ("recover", "time", "positions", "expected"),
    [
        (False, 0.2, [10], [2]),
        (True, 0.2, [10], [1]),
        (True, 0.2, [10, 11], [2, 3]),
        (True, 0.25, [10], [2]),
    ],
)
def test_last_observation_recovery_is_recent_and_unique(recover, time, positions, expected):
    tracker = Tracker(recover_last_observation=recover)
    tracker.update(0, [det(0)])
    tracker.update(0.1, [det(20)])
    tracks = tracker.fork().update(time, [det(x) for x in positions])
    assert [t.id for t in tracks if t.observed] == expected


def test_last_observation_recovery_leaves_an_existing_match_in_place():
    tracker = Tracker(recover_last_observation=True)
    tracker.update(0, [det(0)])
    tracker.update(0.1, [det(20)])
    tracker.update(0.15, [det(30), det(10)])
    result = tracker.update(0.2, [det(10)])
    assert [t.id for t in result if t.observed] == [2]


def test_reset_recovered_motion_reanchors_the_filter_and_preserves_track():
    tracker = Tracker(recover_last_observation=True, reset_recovered_motion=True)
    tracker.update(0, [det(0)])
    tracker.update(0.1, [det(20)])
    branch = tracker.fork()
    observed = branch.update(0.2, [det(10)])
    assert len(observed) == 1
    assert observed[0].id == 1 and observed[0].confirmed and observed[0].observed
    assert observed[0].box == det(10).box
    assert branch.update(0.3, None)[0].box == det(10).box
    control = Tracker()
    control.update(0, [det(0)])
    control.update(0.1, [det(20)])
    assert tracker.update(0.2, [det(45)]) == control.update(0.2, [det(45)])


def test_paced_identity_gate_uses_switch_rate_in_each_pair(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from paced_detector_pilot import screening_gate

    def row(hota, matches, switches):
        return dict(
            result=dict(dropped=0, end_to_end_ms={"p99": 20}),
            metrics=dict(
                complete=dict(HOTA=hota, CLR_TP=matches, IDSW=switches), timely=dict(HOTA=hota)
            ),
        )

    control, pass_candidate, fail_candidate = (
        row(0.40, 100, 4),
        row(0.43, 125, 5),
        row(0.43, 100, 5),
    )
    assert screening_gate(
        [control, pass_candidate, pass_candidate, control], require_identity=True
    )["advance"]
    assert not screening_gate(
        [control, pass_candidate, fail_candidate, control], require_identity=True
    )["advance"]


def test_native_paced_selection_requires_all_offline_checks(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend("scripts")
    import detector_resolution
    from detector_pilot import NATIVE_FASTER_RCNN_CHECKPOINT
    from paced_detector_pilot import native_selection

    import perceptloop

    protocol = dict(
        study="native",
        gate=detector_resolution.GATE,
        arms={"fasterrcnn800": ["fasterrcnn_native", 800]},
        checkpoints={"fasterrcnn_native": list(NATIVE_FASTER_RCNN_CHECKPOINT)},
    )
    (tmp_path / "protocol.json").write_text(json.dumps(protocol))
    monkeypatch.setattr(detector_resolution, "checked_protocol", lambda _root: protocol)
    monkeypatch.setattr(
        detector_resolution, "SOURCE_PACKAGE", Path(perceptloop.__file__).resolve().parent
    )
    checks = dict(hota_gain=True, hota_interval=True, detector_p95=True, identity=True)
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"fasterrcnn800": {"advance": True, "checks": checks}}))
    assert set(native_selection(tmp_path)) == {"protocol", "summary"}
    checks["identity"] = False
    summary.write_text(json.dumps({"fasterrcnn800": {"advance": True, "checks": checks}}))
    with pytest.raises(ValueError, match="development gate"):
        native_selection(tmp_path)


@pytest.mark.parametrize("confidence", [None, 0.2])
def test_native_association_capture_preserves_explicit_score_floor(
    monkeypatch, tmp_path, confidence
):
    monkeypatch.syspath_prepend("scripts")
    import association_study

    calls = []

    def capture(root, data, name, stress, panel, *, confidence):
        calls.append((root, data, name, stress, panel, confidence))

    argv = [
        "association_study.py",
        "capture",
        str(tmp_path),
        "--model",
        "fasterrcnn_native",
        "--stress",
    ]
    if confidence is not None:
        argv.extend(("--confidence", str(confidence)))
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(association_study, "capture", capture)
    association_study.main()
    assert calls == [
        (
            tmp_path,
            Path(".cache/datasets/davis-phase2/DAVIS"),
            "fasterrcnn_native",
            True,
            None,
            confidence,
        )
    ]


@pytest.mark.parametrize(
    ("target", "error"),
    [
        ("cows: [cow, [1]]", None),
        ("dogs-scale: [dog, [1]]", "frozen"),
        ("cat-girl: [cat, [2]]", "separate clips"),
        ("../bear: [bear, [1]]", "Invalid development target"),
    ],
)
def test_additional_association_panel_keeps_evaluation_clips_reserved(
    tmp_path, monkeypatch, target, error
):
    monkeypatch.syspath_prepend("scripts")
    from association_study import development_targets

    panel = tmp_path / "panel.yaml"
    panel.write_text(f"targets:\n  {target}\n")
    spec = {"train": {"bear": "bear"}, "fps": 24}
    if error:
        with pytest.raises(ValueError, match=error):
            development_targets(spec, True, panel)
    else:
        assert development_targets(spec, True, panel) == {"cows": ["cow", [1]]}


def test_motion_and_forced_refresh():
    scheduler = Scheduler(settings("cpu", policy="motion"))
    image = np.zeros((54, 96, 3), np.uint8)
    assert scheduler.decide(0, 0, image).reason == "initial"
    image[0, 0] = 255
    assert not scheduler.decide(1, 0.1, image).detect
    image[:10] = 255
    assert scheduler.decide(2, 0.2, image).reason == "motion"
    assert scheduler.decide(10, 0.7, image).reason == "refresh"


def test_index_gap():
    scheduler = Scheduler(settings("cpu", policy="fixed"))
    image = np.zeros((3, 3, 3), np.uint8)
    assert scheduler.decide(0, 0, image).detect
    assert scheduler.decide(7, 0.2, image).reason == "interval"
    assert scheduler.decide(20, 0.8, image).reason == "refresh"


@pytest.mark.parametrize(
    "overrides",
    [
        {"interval": 0},
        {"refresh_ms": -1},
        {"motion_threshold": float("nan")},
        {"tracking": 1},
        {"policy": "auto"},
    ],
)
def test_validation(overrides):
    with pytest.raises(ValueError):
        settings("cpu", **overrides)


def test_trace(tmp_path):
    path = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
    for _ in range(12):
        writer.write(np.zeros((64, 96, 3), np.uint8))
    writer.release()

    class Count(MockDetector):
        calls = 0

        def predict(self, image):
            self.calls += 1
            return super().predict(image) if self.calls < 4 else []

    detector = Count()
    trace = tmp_path / "trace.jsonl"
    cfg = settings("cpu", policy="fixed", interval=3, width=96, height=64)
    r = run(str(path), cfg, detector, headless=True, offline=True, trace=trace, warmup=2, limit=8)
    assert detector.calls == 5 and r["processed"] == 8 and r["inferred"] == 3
    assert r["skipped"] == 5 and r["inference_samples"] == 3 and r["latency_samples"] == 8
    assert r["captured"] == r["processed"] + r["pending"] + r["dropped"]
    assert r["resources"]["peak_sampled_rss_mib"] > 0
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert rows[1]["detections"] is None and rows[1]["inference_ms"] is None
    assert not rows[1]["tracks"][0]["observed"]
    assert rows[3]["detections"] == 0 and not rows[3]["tracks"]
    assert rows[6]["source_s"] == pytest.approx(0.6)
    with pytest.raises(FileExistsError):
        run(str(path), cfg, detector, trace=trace)
