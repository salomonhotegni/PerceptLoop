import json
from contextlib import closing
from time import perf_counter
from unittest.mock import Mock

import numpy as np
import pytest

from perceptloop.async_detector import AsyncDetector, infer
from perceptloop.core import Detection, Frame, settings
from perceptloop.episodes import Episodes
from perceptloop.inference import MockDetector
from perceptloop.memory import ObjectMemory, descriptor
from perceptloop.pipeline import run
from perceptloop.recovery import RecoveryPlanner, square
from perceptloop.scheduling import Load
from perceptloop.streaming import OfflineFrames
from perceptloop.tracking import Tracker

IMAGE = np.zeros((100, 200, 3), np.uint8)
RIGHT = (170, 30, 190, 50)
LEFT = (5, 20, 20, 40)
CFG = settings("cpu", selective_recovery=True)


def choose(planner, image=IMAGE, tracker=None, memory=None, t=0):
    return planner.choose(image, t, tracker, memory, Load(), 0)


def test_geometry_and_local_change():
    plan = RecoveryPlanner(CFG)
    assert choose(plan) == ((50, 0, 150, 100), "initial_probe")
    assert choose(plan) == (None, "stable")
    assert choose(plan, 255 - IMAGE) == (None, "stable")
    image = 255 - IMAGE
    image[20:40, 170:190] = 0
    assert choose(plan, image) == ((100, 0, 200, 100), "local_motion")
    assert square(IMAGE.transpose(1, 0, 2), (4, 160, 20, 190)) == (0, 100, 100, 200)
    assert square(IMAGE, (-50, 0, -10, 20)) is None
    assert square(IMAGE, (1, 1, 160, 50)) is None


def test_track_priority_and_expiry():
    tr = Tracker()
    tr.update(0, [Detection(LEFT, "cup", 0.9), Detection(RIGHT, "person", 0.8)])
    assert tr.recovery_target(0, 0.18) == ("tentative_track", LEFT)
    tr.update(0.1, [Detection(LEFT, "cup", 0.9)])
    assert tr.recovery_target(0.1, 0.01) == ("uncertain_track", LEFT)
    tr.update(0.2, [])
    assert tr.recovery_target(0.2, 0.18) == ("missed_track", LEFT)
    assert tr.recovery_target(2, 0.18) is None
    tr.update(2, [Detection(RIGHT, "PERSON", 0.99)])
    assert tr.recovery_target(2, 0.18) is None


def test_memory_beats_track_and_does_not_mutate():
    tracker = Tracker()
    tracker.update(0, [Detection(LEFT, "cat", 0.8)])
    with closing(Episodes(None, create=True)) as db:
        memory = ObjectMemory(db, CFG)
        memory.working[42] = (RIGHT, descriptor(255 - IMAGE, RIGHT))
        assert choose(RecoveryPlanner(CFG), IMAGE, tracker, memory) == (
            (100, 0, 200, 100),
            "memory_mismatch",
        )
        assert memory.check(IMAGE) == "memory_mismatch" and not memory.events
        assert choose(RecoveryPlanner(CFG), IMAGE, tracker) == ((0, 0, 100, 100), "tentative_track")


def test_burst_and_refill_bound():
    tracker = Tracker()
    tracker.update(0, [Detection(LEFT, "cat", 0.8)])
    planner = RecoveryPlanner(CFG)
    reasons = [choose(planner, tracker=tracker)[1] for _ in range(41)]
    assert reasons[:5] == [
        "tentative_track",
        "tentative_track",
        "budget",
        "budget",
        "tentative_track",
    ]
    assert reasons.count("tentative_track") == 12
    assert 0 <= planner.credit <= 8


@pytest.mark.parametrize(
    "load,reason",
    [
        (Load(age_ms=50), "deadline"),
        (Load(queue_fraction=0.5), "pressure"),
        (Load(gpu_pct=95), "pressure"),
        (Load(free_mib=1), "pressure"),
        (Load(busy=True), "pressure"),
    ],
)
def test_pressure_and_deadline_preserve_credit(load, reason):
    planner = RecoveryPlanner(settings("cpu", async_inference=True, selective_recovery=True))
    assert planner.choose(IMAGE, 0, None, None, load, 100) == (None, reason)
    assert planner.credit == 8 and planner.previous is None


def test_trace_and_accounting(tmp_path):
    class Empty(MockDetector):
        def predict(self, image):
            return []

    trace = tmp_path / "trace.jsonl"
    result = run(
        OfflineFrames(iter([IMAGE] * 6), 24), CFG, Empty(), headless=True, offline=True, trace=trace
    )
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert result["recovery_reasons"] == {"initial_probe": 1, "stable": 5}
    assert result["detector_passes"] == 7 and result["inferred"] == 6
    assert rows[0]["recovery_reason"] == "initial_probe"
    assert all(r["recovery_box"] is None for r in rows[1:])
    assert not result["persistent"]


def test_settings_validation(tmp_path):
    path = tmp_path / "select.yaml"
    path.write_text("selective_recovery: true")
    assert settings("cpu", path).selective_recovery
    with pytest.raises(ValueError):
        settings("cpu", path, recovery=True)
    with pytest.raises(ValueError):
        settings("cpu", selective_recovery=1)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_supplement_cannot_refresh_track_with_clipped_edge(asynchronous):
    primary = Detection((170, 0, 200, 40), "truck", 0.9)
    clipped = Detection((0, 20, 45, 65), "car", 0.8)
    interior = Detection((52, 25, 85, 58), "cup", 0.95)
    detector = Mock()
    detector.predict.side_effect = [[primary], [clipped, interior]]
    frame = Frame(1, perf_counter(), IMAGE)
    crop = (0, 0, 100, 100)
    if asynchronous:
        tracker = Tracker()
        memory = Mock()
        with closing(AsyncDetector(detector, 5000, require_interior=True)) as worker:
            worker.submit(frame, 0, None, tracker, crop)
            worker.poll(tracker, memory, 0, drain=True)
            dets = memory.update.call_args.kwargs["detections"]
    else:
        dets, _ = infer(detector, frame, None, crop, require_interior=True)
    assert dets == [primary, interior]


def test_selective_filter_does_not_change_legacy_center_mode():
    class EdgeDetector(MockDetector):
        def predict(self, image):
            return [] if image.shape[1] == 200 else [Detection((10, 0, 70, 50), "car", 0.85)]

    for cfg, expected in [(CFG, 0), (settings("cpu", recovery=True), 1)]:
        result = run(
            OfflineFrames(iter([IMAGE]), 24), cfg, EdgeDetector(), offline=True, headless=True
        )
        assert result["recovery_calls"] == 1 and result["detections"] == expected
