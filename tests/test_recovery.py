import json
from contextlib import closing
from time import perf_counter
from unittest.mock import Mock

import numpy as np
import pytest

from perceptloop.async_detector import AsyncDetector, infer
from perceptloop.core import Detection, Frame, settings
from perceptloop.inference import MockDetector, recovery_box, supplement
from perceptloop.pipeline import run
from perceptloop.streaming import OfflineFrames
from perceptloop.tracking import Tracker

IMAGE = np.zeros((80, 160, 3), np.uint8)
ROI = (40, 0, 120, 80)
D = Detection((10, 10, 30, 30), "car", 0.8)
FULL = Detection((50, 10, 70, 30), "car", 0.8)


def test_geometry_and_settings():
    assert recovery_box(IMAGE) == ROI
    assert recovery_box(IMAGE.transpose(1, 0, 2)) == (0, 40, 80, 120)
    assert recovery_box(IMAGE[:, :90]) is None
    assert recovery_box(IMAGE[:16]) is None
    with pytest.raises(ValueError):
        settings("cpu", recovery=1)


def test_recovery_keeps_primary_filters_conflicts_and_translates():
    feature = Mock()
    det = Mock()
    det.predict.return_value = [
        D,
        Detection(D.box, "truck", 0.98),
        Detection((1, 2, 10, 12), "cup", 0.95),
        Detection((35, 35, 55, 55), "Person", 0.99),
        Detection((40, 10, 60, 30), "dog", 0.7, feature),
        Detection((41, 10, 61, 30), "dog", 0.6),
    ]
    primary = [FULL]
    assert supplement(det, IMAGE, primary, ROI) == [
        FULL,
        Detection((80, 10, 100, 30), "dog", 0.7, feature),
    ]
    assert primary == [FULL]
    feature.assert_not_called()


def test_no_nested_roi():
    detector = Mock()
    detector.predict.return_value = [D]
    result, _ = infer(detector, Frame(1, 0, IMAGE), ROI, ROI)
    assert result == [FULL] and detector.predict.call_count == 1


@pytest.mark.parametrize("enabled,pressure,count", [(False, 0, 0), (True, 0, 2), (True, 0.5, 0)])
def test_run_counts_and_trace(tmp_path, enabled, pressure, count):
    stream = OfflineFrames(iter([IMAGE, IMAGE]), 24)
    stream.pressure = pressure
    trace = tmp_path / "trace.jsonl"
    detector = MockDetector()
    detector.predict = Mock(side_effect=lambda frame: [D] if frame.shape[1] == 80 else [])
    result = run(
        stream,
        settings("cpu", tracking=True, recovery=enabled),
        detector,
        offline=True,
        headless=True,
        trace=trace,
    )
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert result["processed"] == result["inferred"] == result["full_calls"] == 2
    assert result["recovery_calls"] == count
    assert result["detector_passes"] == detector.predict.call_count == 2 + count
    assert rows[-1]["recovery_box"] == (list(ROI) if count else None)
    if count:
        assert not rows[0]["tracks"][0]["confirmed"]
        assert rows[1]["tracks"][0]["confirmed"]
        assert rows[1]["tracks"][0]["measurement"] == list(FULL.box)
    else:
        assert not rows[-1]["tracks"]


@pytest.mark.parametrize("now,stale", [(0, False), (10, True)])
def test_async_atomic_delivery(now, stale):
    detector = Mock()
    detector.predict.side_effect = [[], [D]]
    memory = Mock()
    with closing(AsyncDetector(detector, 5000)) as worker:
        tracker = Tracker()
        worker.submit(Frame(0, perf_counter(), IMAGE), 0, None, tracker, ROI)
        current, done = worker.poll(tracker, memory, now, drain=True)
        assert done.stale == stale and done.detections == 1
        if stale:
            assert not current.states
            memory.update.assert_not_called()
        else:
            assert memory.update.call_args.kwargs["detections"] == [FULL]
            assert memory.update.call_args.kwargs["roi"] is None
            assert current.states[0].hits == 1


@pytest.mark.parametrize("telemetry", [{"free_mib": 1}, {"gpu_util_pct": 95}])
def test_gpu_pressure_keeps_primary_only(monkeypatch, telemetry):
    resources = Mock()
    resources.sample.return_value = telemetry
    monkeypatch.setattr("perceptloop.pipeline.Resources", lambda enabled: resources)
    detector = MockDetector()
    detector.device = "cuda"
    result = run(
        OfflineFrames(iter([IMAGE]), 24),
        settings("cpu", recovery=True, min_free_mib=512),
        detector,
        offline=True,
        headless=True,
    )
    assert result["recovery_calls"] == 0
    assert result["detector_passes"] == result["inferred"] == 1


def test_stage_attribution(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from coverage_study import stage

    tracker = Tracker()
    tentative = tracker.update(0, [FULL])
    confirmed = tracker.update(0.1, [FULL])
    assert stage(None, "car", [], [], {}) == 0
    assert stage(D.box, "car", [], [], {}) == 1
    assert stage(D.box, "car", [FULL], [], {}) == 2
    assert stage(FULL.box, "car", [FULL], tentative, {}) == 3
    assert stage(FULL.box, "car", [FULL], confirmed, {}) == 4
    assert stage(FULL.box, "car", [FULL], confirmed, {1: 5}) == 5
