import json
from contextlib import closing
from pathlib import Path
from threading import Event
from time import perf_counter
from unittest.mock import Mock

import numpy as np
import pytest

from perceptloop.async_detector import AsyncDetector
from perceptloop.core import Detection, Frame, settings
from perceptloop.inference import MockDetector
from perceptloop.pipeline import run
from perceptloop.scheduling import Load, Scheduler
from perceptloop.tracking import Tracker

IMAGE = np.zeros((54, 96, 3), np.uint8)
BOX = Detection((2, 2, 20, 20), "cup", 0.95)


def test_single_flight_and_delayed_correction():
    started, release = Event(), Event()

    def predict(image):
        started.set()
        assert release.wait(5)
        return [BOX]

    detector = Mock(predict=predict)
    tracker = Tracker()
    memory = Mock()
    frame = Frame(4, perf_counter(), IMAGE)
    with closing(AsyncDetector(detector, 5000)) as worker:
        worker.submit(frame, 0.1, None, tracker)
        try:
            assert started.wait(3)
            assert worker.poll(tracker, memory, 0.15) == (tracker, None)
            with pytest.raises(RuntimeError, match="one detector"):
                worker.submit(frame, 0.15, None, tracker)
            assert not tracker.update(0.15, None)
        finally:
            release.set()
        corrected, result = worker.poll(tracker, memory, 0.2, drain=True)
        assert not result.stale and result.frame == 4
        assert memory.update.call_args.args[0] == 0.1
        assert memory.update.call_args.args[1] is IMAGE
        track = corrected.update(0.2, None)[0]
        assert track.age_since_seen == pytest.approx(0.1) and not track.observed
        assert not tracker.states


def test_stale_result_never_updates_memory_or_tracker():
    tracker = Tracker()
    memory = Mock()
    with closing(AsyncDetector(MockDetector(), 100)) as worker:
        worker.submit(Frame(1, perf_counter(), IMAGE), 0, None, tracker)
        current, result = worker.poll(tracker, memory, 0.3, drain=True)
        assert current is tracker and result.stale and worker.stale == 1
        memory.update.assert_not_called()


def test_async_empty_is_evidence_and_error_propagates():
    tracker = Tracker()
    tracker.update(0, [BOX])
    detector = Mock()
    detector.predict.side_effect = [[], RuntimeError("worker failed")]
    with closing(AsyncDetector(detector, 5000)) as worker:
        worker.submit(Frame(1, perf_counter(), IMAGE), 0.1, None, tracker)
        current, done = worker.poll(tracker, None, 0.2, drain=True)
        assert done.detections == 0 and not current.states
        worker.submit(Frame(2, perf_counter(), IMAGE), 0.2, None, current)
        with pytest.raises(RuntimeError, match="worker failed"):
            worker.poll(current, None, 0.3, drain=True)


def test_busy_and_latency_do_not_consume_refresh():
    scheduler = Scheduler(
        settings("cpu", async_inference=True, deadline_ms=100, policy="fixed", interval=1)
    )
    scheduler.decide(0, 0, IMAGE)
    scheduler.observe(80)
    assert (
        scheduler.decide(1, 0.1, IMAGE, load=Load(queue_fraction=0.5, age_ms=25)).reason
        == "defer_latency"
    )
    assert scheduler.decide(2, 0.5, IMAGE, load=Load(busy=True)).reason == "busy"
    assert scheduler.last_index == 0
    assert (
        scheduler.decide(3, 0.6, IMAGE, load=Load(queue_fraction=0.5, age_ms=30)).reason
        == "refresh"
    )


def test_invalid_mode_and_config():
    with pytest.raises(ValueError, match="paced"):
        run("missing", settings("cpu", async_inference=True), MockDetector(), offline=True)
    for invalid in [dict(deadline_ms=0), dict(async_inference=1)]:
        with pytest.raises(ValueError):
            settings("cpu", **invalid)


def test_render_does_not_mutate_inflight_frame(tmp_path, monkeypatch):
    import cv2

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from smoke import clip

    path = tmp_path / "source.avi"
    clip(path, 3)
    rendered = Event()
    detector = MockDetector()

    def predict(image):
        assert rendered.wait(5)
        assert image[:40].max() < 32
        return []

    monkeypatch.setattr(detector, "predict", predict)
    monkeypatch.setattr(cv2, "imshow", lambda *args: rendered.set())
    monkeypatch.setattr(cv2, "waitKey", lambda *args: 27)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    result = run(str(path), settings("cpu", async_inference=True), detector)
    assert result["rendered"] == result["processed"] == result["inferred"] == 1


def test_full_timeline_and_drained_last_request(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from realtime import timeline
    from smoke import clip

    track = dict(label="cup", id=4, box=[1, 1, 4, 4])
    rows = [dict(frame=i, end_to_end_ms=ms, tracks=[track]) for i, ms in [(1, 10), (3, 40)]]
    all_frames, timely = timeline(rows, ["cup"] * 5, 30)
    assert [len(r["tracks"]) for r in all_frames] == [0, 1, 0, 1, 0]
    assert [len(r["tracks"]) for r in timely] == [0, 1, 0, 0, 0]
    with pytest.raises(ValueError):
        timeline(rows[::-1], ["cup"] * 5, 30)
    path = tmp_path / "clip.avi"
    clip(path, 4)
    trace = tmp_path / "frames.jsonl"
    result = run(
        str(path),
        settings("cpu", async_inference=True, deadline_ms=5000),
        MockDetector(),
        headless=True,
        limit=1,
        trace=trace,
    )
    assert result["accepted"] == result["inferred"] == 1
    assert result["drained"]["frame"] == json.loads(trace.read_text())["frame"]
    assert json.loads(trace.read_text())["tracks"] == []
