from collections import deque
from contextlib import closing
from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest

from perceptloop.async_detector import AsyncDetector, upper_cost
from perceptloop.core import Detection, Frame, settings
from perceptloop.inference import MockDetector
from perceptloop.pipeline import run
from perceptloop.scheduling import Load, Scheduler
from perceptloop.tracking import Tracker

IMAGE = np.zeros((100, 200, 3), np.uint8)
CROP = (50, 0, 150, 100)
PRIMARY = Detection((10, 5, 45, 50), "cup", 0.95)
CFG = settings(
    "cpu",
    policy="resource",
    async_inference=True,
    deadline_aware=True,
    deadline_ms=200,
    selective_recovery=True,
)


@pytest.mark.parametrize(
    "delay,cost,aware,veto",
    [(100, 70, True, False), (100, 80, True, True), (120, 80, True, True), (120, 80, False, False)],
)
def test_reserve_and_collection(monkeypatch, delay, cost, aware, veto):
    monkeypatch.syspath_prepend("scripts")
    from deadline_report import stages

    ticks = iter([0.01, delay / 1000, 0.15, 0.17])
    monkeypatch.setattr("perceptloop.async_detector.perf_counter", lambda: next(ticks))
    memory = Mock()
    tracker = Tracker()
    detector = Mock()
    detector.predict.side_effect = [[PRIMARY], []]
    with closing(AsyncDetector(detector, 200, deadline_aware=aware)) as worker:
        worker.crops.append(cost)
        worker.pickup.append(20)
        worker.submit(Frame(0, 0, IMAGE), 0, None, tracker, CROP)
        _, result = worker.poll(tracker, memory, 0, drain=True)
        assert not result.stale and result.crop_veto == veto
        assert detector.predict.call_count == (1 if veto else 2)
        assert memory.update.call_args.kwargs["detections"] == [PRIMARY]
        assert result.dispatch_ms == pytest.approx(10)
        assert result.primary_ms == pytest.approx(delay - 10)
        assert (result.crop_ms is None) == veto
        assert result.collection_ms == pytest.approx(150 - delay if veto else 20)
        stages(asdict(result), True, aware, 200)
        with pytest.raises(ValueError):
            stages(asdict(result) | dict(delivery_ms=0), True, aware, 200)


def test_cold_start_and_source_deadline(monkeypatch):
    ticks = iter([0, 0.11, 0.12])
    monkeypatch.setattr("perceptloop.async_detector.perf_counter", lambda: next(ticks))
    tracker = Tracker()
    memory = Mock()
    with closing(AsyncDetector(MockDetector(), 200, deadline_aware=True)) as worker:
        worker.submit(Frame(0, 0, IMAGE), 0, None, tracker, CROP)
        same, result = worker.poll(tracker, memory, 0.21, drain=True)
        assert same is tracker and result.stale and result.crop_veto
        assert result.crop_reserve_ms == pytest.approx(110)
        memory.update.assert_not_called()


def test_bounded_prediction_relearns_after_stalls():
    assert upper_cost(deque()) == 0
    assert upper_cost(deque([5, 2, 1, 3, 4])) == 4
    tracker = Tracker()
    with closing(AsyncDetector(MockDetector(), 5000, deadline_aware=True)) as worker:
        worker.crops.append(6000)
        from time import perf_counter

        for i in range(33):
            worker.submit(Frame(i, perf_counter(), IMAGE), i, None, tracker, CROP)
            tracker, done = worker.poll(tracker, None, i, drain=True)
            assert done.crop_veto == (i < 32)
        assert len(worker.primary) == len(worker.pickup) == 32
        assert len(worker.crops) == 1 and worker.primary_budget_ms > 0


def test_resource_predictor_keeps_refresh_and_fresh_probes():
    scheduler = Scheduler(CFG)
    old = Load(age_ms=60, primary_budget_ms=150)
    assert scheduler.decide(0, 0, IMAGE, load=old).reason == "initial"
    assert scheduler.decide(1, 0.2, IMAGE, load=old).reason == "defer_latency"
    assert scheduler.last_index == 0
    assert scheduler.decide(2, 0.5, IMAGE, load=old).reason == "refresh"
    assert scheduler.decide(
        3, 0.7, IMAGE, risk="missing", load=Load(age_ms=5, primary_budget_ms=300)
    ).detect
    assert scheduler.decide(4, 1.3, IMAGE, load=Load(busy=True)).reason == "busy"


def test_invalid_modes_and_yaml(tmp_path):
    for overrides in ({}, {"async_inference": True}, {"policy": "resource"}):
        with pytest.raises(ValueError, match="deadline_aware"):
            settings("cpu", deadline_aware=True, **overrides)
    profile = tmp_path / "test.yaml"
    profile.write_text("policy: resource\nasync_inference: true\ndeadline_aware: true")
    assert settings("cpu", profile).deadline_aware
    with pytest.raises(ValueError):
        settings("cpu", profile, deadline_aware=1)


def test_drain_counts_actual_passes(tmp_path, monkeypatch):
    import cv2

    from perceptloop.recovery import RecoveryPlanner

    planner = RecoveryPlanner(CFG)
    monkeypatch.setattr("perceptloop.pipeline.RecoveryPlanner", lambda cfg: planner)
    video = tmp_path / "one.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (200, 100))
    try:
        writer.write(IMAGE)
    finally:
        writer.release()
    # Force a cold veto regardless of system timing or source frame readiness.
    original = AsyncDetector.submit

    def submit(self, *args, **kwargs):
        self.crops.append(1000)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AsyncDetector, "submit", submit)
    result = run(str(video), CFG, MockDetector(), headless=True)
    assert result["drained"]["crop_veto"] and result["crop_vetoes"] == 1
    assert result["recovery_calls"] == 0 and result["detector_passes"] == 1
    assert result["inferred"] == result["processed"] == 1
    assert planner.credit == 8


def test_coverage_penalizes_drops_and_resets_at_cuts(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from deadline_report import coverage

    box = [1, 1, 20, 20]
    targets = dict(
        labels=["cup"] * 5,
        truth=[dict(frame=i, tracks=[dict(id=i // 4, box=box)]) for i in range(5)],
    )

    def hit(oid, label="cup"):
        return [dict(label=label, object_id=oid, box=box)]

    out = {0: (1, hit(1)), 1: (1, hit(2, "dog")), 3: (40, hit(3)), 4: (1, hit(4))}
    assert coverage(targets, out, 30)["total"] == dict(
        targets=5, covered=3, timely=2, linked=3, changes=1, transitions=1
    )


def test_return_pairs_require_support_and_do_not_bridge_missing_clips(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from deadline_report import coverage

    box = [0, 0, 10, 10]
    ids = [2, 2, 2, 3, 2, 2, 2, 2, 4, 4, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3]
    targets = dict(
        labels=["car"] * len(ids),
        truth=[dict(frame=i, tracks=[dict(id=i // 4, box=box)]) for i in range(len(ids))],
    )
    outputs = {i: (1, [dict(label="car", box=box, object_id=oid)]) for i, oid in enumerate(ids)}
    assert coverage(targets, outputs, 30)["repeats"]["car"] == dict(pairs=4, supported=2, same=1)


def test_gate_replay_uses_only_past_costs(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from deadline_report import replay_gate

    first = dict(
        dispatch_ms=5, primary_ms=60, crop_ms=105, collection_ms=10, stale=False, crop_veto=False
    )
    second = first | dict(primary_ms=90, crop_ms=45, stale=False)
    assert replay_gate([first, second], 200, False) == dict(
        veto_stale=0, veto_timely=1, keep_timely=1, keep_stale=0
    )
    aware = [
        first | dict(crop_reserve_ms=60),
        second | dict(crop_reserve_ms=115, crop_ms=None, crop_veto=True),
    ]
    assert replay_gate(aware, 200, True) is None
    aware[1]["crop_reserve_ms"] = 45
    with pytest.raises(ValueError, match="Noncausal"):
        replay_gate(aware, 200, True)


@pytest.mark.parametrize("extra,stale", [(0, False), (0.000001, True)])
def test_fractional_frame_deadline(monkeypatch, extra, stale):
    ticks = iter([0.01, 0.08, 0.19])
    monkeypatch.setattr("perceptloop.async_detector.perf_counter", lambda: next(ticks))
    tracker = Tracker()
    with closing(AsyncDetector(MockDetector(), 200)) as worker:
        worker.submit(Frame(2243, 0, IMAGE), 2243 / 30, None, tracker)
        _, result = worker.poll(tracker, None, 2249 / 30 + extra, drain=True)
        assert result.stale == stale


@pytest.mark.parametrize("aware", [True, False])
def test_warmup_thread_and_counts(tmp_path, monkeypatch, aware):
    from dataclasses import replace
    from threading import get_ident

    import cv2

    video = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (200, 100))
    try:
        writer.write(IMAGE)
    finally:
        writer.release()
    ids = []
    detector = MockDetector()

    def predict(image):
        ids.append(get_ident())
        return []

    monkeypatch.setattr(detector, "predict", predict)
    result = run(
        str(video),
        replace(CFG, deadline_aware=aware, selective_recovery=False),
        detector,
        headless=True,
        warmup=2,
    )
    assert len(ids) == 3 and ids[0] == ids[1]
    assert (ids[0] == ids[2]) == aware
    assert result["warmup"] == 2 and result["inferred"] == result["detector_passes"] == 1
