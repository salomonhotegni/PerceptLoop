import json
from dataclasses import replace
from threading import Event, get_ident
from unittest.mock import Mock

import numpy as np
import pytest

from perceptloop.async_detector import AsyncDetector
from perceptloop.core import Frame, settings
from perceptloop.inference import MockDetector
from perceptloop.memory import ObjectMemory
from perceptloop.pipeline import run
from perceptloop.streaming import Stream

CFG = settings(
    "cpu",
    event_driven=True,
    async_inference=True,
    policy="fixed",
    interval=10,
    refresh_ms=5000,
    deadline_ms=5000,
    robust_memory=True,
    long_reid_hours=2,
)
IMAGE = np.zeros((54, 96, 3), np.uint8)


def capture(tmp_path, monkeypatch, read):
    path = tmp_path / "source.avi"
    path.touch()
    cap = Mock()
    cap.get.return_value = 30
    cap.read.side_effect = read
    monkeypatch.setattr("perceptloop.streaming.cv2.VideoCapture", lambda _: cap)
    return str(path), cap


@pytest.mark.parametrize("eof", [True, False])
@pytest.mark.parametrize("empty", [True, False])
def test_capture_waits_for_correction_on_owner_thread(tmp_path, monkeypatch, eof, empty):
    owner = get_ident()
    committed = Event()
    waiting = Event()
    poll = AsyncDetector.poll

    def observe_poll(self, *args, **kwargs):
        result = poll(self, *args, **kwargs)
        if result[1] is None:
            waiting.set()
        return result

    # Force the first check to find an unfinished job. Only the detector
    # completion can wake the loop while capture waits for the correction.
    monkeypatch.setattr(AsyncDetector, "poll", observe_poll)
    calls = []
    original = ObjectMemory.update

    def update(self, t, image, tracks, detected, **kwargs):
        assert get_ident() == owner
        original(self, t, image, tracks, detected, **kwargs)
        calls.append((t, detected, len(tracks)))
        committed.set()

    monkeypatch.setattr(ObjectMemory, "update", update)

    def frames():
        yield True, IMAGE
        # The next frame is unavailable until the main loop consumes the result.
        assert committed.wait(4)
        if not eof:
            yield True, IMAGE
        yield False, None

    class Detector(MockDetector):
        def predict(self, image):
            assert get_ident() != owner
            assert waiting.wait(3)
            return [] if empty else super().predict(image)

    source, cap = capture(tmp_path, monkeypatch, frames())
    trace = tmp_path / "trace.jsonl"
    result = run(source, CFG, Detector(), headless=True, trace=trace, db=tmp_path / "test.sqlite")
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert calls == [(0, True, int(not empty))]
    assert len(rows) == result["captured"] == result["processed"] == (1 if eof else 2)
    assert result["between_frames"] == result["inferred"] == result["accepted"] == 1
    assert result["pending"] == result["dropped"] == result["rendered"] == 0
    assert result["event_wakeups"] <= result["captured"] + 2
    assert rows[0]["completion"] is None and not rows[0]["tracks"]
    if eof:
        done = result["drained"]
        assert done["output_ms"] is None
    else:
        assert result["drained"] is None
        done = rows[1]["completion"]
        assert rows[1]["memory_update_ms"] is not None
        assert done["output_ms"] >= done["applied_ms"]
        assert bool(rows[1]["tracks"]) != empty
    assert done["between_frames"] and done["frame"] == 0
    assert done["applied_ms"] >= done["delivery_ms"] >= done["inference_ms"]
    cap.release.assert_called_once()


def test_already_queued_frame_wins_and_latest_frame_is_retained(tmp_path, monkeypatch):
    source, cap = capture(tmp_path, monkeypatch, [])
    stream = Stream(source, replace(CFG, buffer=1))
    try:
        for i in range(3):
            stream._publish(Frame(i, 0, IMAGE))
        stream.done.set()
        idle = Mock()
        assert stream.next_frame(idle).index == 2
        assert stream.next_frame(idle) is None
        idle.assert_not_called()
        assert stream.dropped == 2 and stream.wakeups == 0
    finally:
        cap.release()


def test_signal_during_idle_is_not_lost(tmp_path, monkeypatch):
    source, cap = capture(tmp_path, monkeypatch, [])
    stream = Stream(source, CFG)
    try:
        stream.next_frame(lambda: stream._publish(Frame(0, 0, IMAGE)))
        assert stream.wakeups == 1
    finally:
        cap.release()


def test_worker_failure_wakes_loop_and_releases_capture(tmp_path, monkeypatch):
    failed = Event()

    def frames():
        yield True, IMAGE
        assert failed.wait(4)
        yield False, None

    source, cap = capture(tmp_path, monkeypatch, frames())

    def error(_):
        failed.set()
        raise RuntimeError("detector stopped")

    detector = MockDetector()
    detector.predict = error
    with pytest.raises(RuntimeError, match="detector stopped"):
        run(source, CFG, detector, headless=True)
    cap.release.assert_called_once()


def test_invalid_event_config(tmp_path):
    with pytest.raises(ValueError, match="event_driven"):
        settings("cpu", event_driven=True)
    with pytest.raises(ValueError, match="event_driven"):
        settings("cpu", event_driven=1, async_inference=True)
    profile = tmp_path / "test.yaml"
    profile.write_text("async_inference: true\nevent_driven: true")
    assert settings("cpu", profile).event_driven
    assert not settings("cpu", profile, event_driven=False).event_driven


def test_delivery_metrics_exclude_stale_and_drained_output(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from deadline_report import delivery_metrics

    job = dict(between_frames=True, delivery_ms=10, applied_ms=12, output_ms=35, stale=False)
    stale = job | dict(applied_ms=None, output_ms=None, stale=True)
    drain = job | dict(output_ms=None, between_frames=False)
    result = dict(
        config=dict(event_driven=True),
        event_wakeups=7,
        between_frames=2,
        captured=4,
        inferred=3,
        drained=drain,
        process_cpu_seconds=1.5,
        seconds=1,
    )
    jobs = [job, stale, drain]
    values = delivery_metrics(jobs, result)
    assert values["output_ms"]["n"] == 1 and values["applied_ms"]["n"] == 2
    assert values["process_cpu_pct"] == 150
    with pytest.raises(ValueError, match="wakeup"):
        delivery_metrics(jobs, result | dict(event_wakeups=9))
    with pytest.raises(ValueError, match="timing"):
        delivery_metrics([job | dict(output_ms=5), stale, drain], result)


def test_capture_failure_while_waiting_does_not_hide_error(tmp_path, monkeypatch):
    def read():
        raise OSError("capture failure")

    source, cap = capture(tmp_path, monkeypatch, read)
    with pytest.raises(OSError, match="capture failure"):
        run(source, CFG, MockDetector(), headless=True)
    cap.release.assert_called_once()


def test_stall_timeout_is_not_reset_by_notifications(tmp_path, monkeypatch):
    source, cap = capture(tmp_path, monkeypatch, [])
    stream = Stream(source, CFG)
    ticks = iter([10, 14, 21])
    monkeypatch.setattr("perceptloop.streaming.perf_counter", lambda: next(ticks))
    calls = []

    def wait(seconds):
        calls.append(seconds)
        return len(calls) == 1

    monkeypatch.setattr(stream.activity, "wait", wait)
    try:
        with pytest.raises(TimeoutError, match="stalled"):
            stream.next_frame()
        assert calls == [6, 0]
    finally:
        cap.release()
