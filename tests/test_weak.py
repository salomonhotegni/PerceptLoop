import json
import sys

import cv2
import numpy as np
import pytest

from perceptloop import cli, pipeline
from perceptloop.core import Detection, settings
from perceptloop.tracking import Tracker


def det(confidence, x=0, label="cup"):
    return Detection((x, 0, x + 100, 100), label, confidence)


def test_weak_detection_continues_a_confirmed_track():
    tracker = Tracker(start_confidence=0.4)
    tracker.update(0.0, [det(0.9)])
    tracker.update(0.1, [det(0.9)])
    for i in range(2, 30):
        (track,) = tracker.update(i / 10, [det(0.2)])
        assert track.id == 1 and track.observed and not track.misses
        assert track.last_confidence == 0.2


def test_weak_detection_never_starts_or_confirms_a_track():
    tracker = Tracker(start_confidence=0.4)
    assert tracker.update(0.0, [det(0.39)]) == []
    assert tracker.update(0.1, [det(0.4)])[0].id == 1
    assert tracker.update(0.2, [det(0.39)]) == []  # A tentative track still needs a strong one.


def test_strong_detections_match_first_and_weak_ones_need_overlap():
    tracker = Tracker(start_confidence=0.4)
    for t in (0.0, 0.1):
        tracker.update(t, [det(0.9)])
    # The weak box fits better, but the strong one is matched first.
    (track,) = tracker.update(0.2, [det(0.2), det(0.8, x=20)])
    assert track.last_confidence == 0.8
    for weak in (det(0.2, x=70), det(0.2, x=20, label="bowl")):
        (track,) = tracker.fork().update(0.3, [weak])
        assert track.misses == 1


def test_off_by_default_and_kept_by_snapshots():
    assert Tracker().update(0.0, [det(0.01)])[0].id == 1
    branch = Tracker(start_confidence=0.4, weak_iou=0.7).fork()
    assert (branch.start_confidence, branch.weak_iou) == (0.4, 0.7)


def test_setting():
    assert settings("cpu").detector_confidence == 0.4
    assert settings("cpu", keep_confidence=0.1).detector_confidence == 0.1
    for value in (0, 0.4, 0.5, "0.1"):
        with pytest.raises(ValueError, match="keep_confidence"):
            settings("cpu", keep_confidence=value)


def test_cli_keeps_a_wavering_object(tmp_path, monkeypatch, capsys):
    path = str(tmp_path / "video.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    for _ in range(20):
        writer.write(np.zeros((120, 160, 3), np.uint8))
    writer.release()

    class Wavering:
        device, precision = "cpu", "mock"

        def __init__(self, cfg, **_):
            self.floor, self.calls = cfg.detector_confidence, 0

        def predict(self, image):
            self.calls += 1
            found = det(0.8 if self.calls <= 5 else 0.2)
            return [found] if found.confidence >= self.floor else []

        def memory(self):
            return {}

    monkeypatch.setattr(cli, "SSDLite", Wavering)
    argv = [
        "perceptloop",
        "benchmark",
        "--source",
        path,
        "--backend",
        "ssdlite",
        "--narrate",
        "--narrate-after",
        "0",
    ]
    for extra, gone in (([], True), (["--keep-confidence", "0.1"], False)):
        monkeypatch.setattr(sys, "argv", argv + extra)
        assert cli.main() == 0
        out = capsys.readouterr()
        assert json.loads(out.out)["processed"] == 20
        lines = [line for line in out.err.splitlines() if "cup #" in line]
        assert len(lines) == 1 + gone, lines


def test_enables_tracking(tmp_path, monkeypatch):
    built = []
    monkeypatch.setattr(pipeline, "Tracker", lambda **k: built.append(k) or Tracker(**k))
    path = str(tmp_path / "v.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    writer.write(np.zeros((64, 64, 3), np.uint8))
    writer.release()
    from perceptloop.inference import MockDetector

    cfg = settings("cpu", keep_confidence=0.1)
    pipeline.run(path, cfg, MockDetector(), offline=True, headless=True)
    assert built[0]["start_confidence"] == 0.4
