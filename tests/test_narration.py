import io
import json
import re
import sys

import cv2
import numpy as np
import pytest

from perceptloop.cli import main
from perceptloop.core import settings
from perceptloop.inference import MockDetector
from perceptloop.narration import Narrator
from perceptloop.pipeline import run
from perceptloop.tracking import Track


def track(tid, label="cup", confirmed=True):
    return Track(tid, label, (0, 0, 10, 10), 0.9, True, confirmed, 0, 0.0, 1.0)


@pytest.fixture
def video(tmp_path):
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 96))
    assert writer.isOpened()
    for i in range(10):
        writer.write(np.full((96, 160, 3), i * 10, np.uint8))
    writer.release()
    return path


def test_confirmed_tracks_appear_and_leave_once():
    out = io.StringIO()
    narrator = Narrator(out, live=False)
    narrator.update(0.0, [track(1, confirmed=False)], None)
    narrator.update(0.5, [track(1), track(2, "orange")], None)
    narrator.update(1.0, [track(1), track(2, "orange")], None)
    narrator.update(1.5, [track(2, "orange")], None)
    assert out.getvalue().splitlines() == [
        "    0.5 s  cup #1 appeared",
        "    0.5 s  orange #2 appeared",
        "    1.5 s  cup #1 is no longer tracked",
    ]
    assert narrator.lines == 3


def test_memory_events_use_object_ids_and_skip_repeats():
    out = io.StringIO()
    narrator = Narrator(out, live=False, cooldown=2.0)
    bear = [track(7, "teddy bear")]
    narrator.update(
        1.0,
        bear,
        [
            dict(kind="appeared", track_id=7, object_id=3),
            dict(kind="seen", track_id=7, object_id=3),
        ],
    )
    narrator.update(1.5, bear, [dict(kind="moved", track_id=7, object_id=3)])
    narrator.update(2.0, bear, [dict(kind="moved", track_id=7, object_id=3)])
    narrator.update(4.0, [], [dict(kind="track_lost", track_id=7, object_id=3)])
    narrator.update(
        9.0, [track(9, "teddy bear")], [dict(kind="reappeared", track_id=9, object_id=3)]
    )
    narrator.update(9.5, [], [dict(kind="moved", track_id=99, object_id=5), dict(kind="moved")])
    assert out.getvalue().splitlines() == [
        "    1.0 s  teddy bear #3 appeared",
        "    1.5 s  teddy bear #3 moved",
        "    4.0 s  teddy bear #3 is no longer tracked",
        "    9.0 s  teddy bear #3 reappeared",
        "    9.5 s  object #5 moved",
    ]


def test_live_lines_use_the_clock():
    out = io.StringIO()
    Narrator(out, live=True).update(0.0, [track(1)], None)
    assert re.fullmatch(r"\d\d:\d\d:\d\d  cup #1 appeared\n", out.getvalue())


def test_run_narrates_tracks_to_a_new_file(video, tmp_path):
    out = tmp_path / "events.txt"
    r = run(video, settings("cpu"), MockDetector(), offline=True, headless=True, narrate=out)
    lines = out.read_text().splitlines()
    assert r["tracking_enabled"] and r["narrated"] == len(lines) == 1
    assert lines[0].endswith("mock #1 appeared")


def test_run_narrates_memory_events(video, tmp_path):
    out = tmp_path / "events.txt"
    cfg = settings("cpu", policy="memory")
    r = run(
        video,
        cfg,
        MockDetector(),
        offline=True,
        headless=True,
        db=tmp_path / "memory.sqlite",
        narrate=out,
    )
    lines = out.read_text().splitlines()
    assert r["narrated"] == len(lines) >= 1
    assert lines[0].endswith("mock #1 appeared")


def test_run_refuses_existing_narration_file(video, tmp_path):
    out = tmp_path / "events.txt"
    out.write_text("keep")
    with pytest.raises(FileExistsError):
        run(video, settings("cpu"), MockDetector(), offline=True, headless=True, narrate=out)
    assert out.read_text() == "keep"


def test_cli_narrates_on_stderr_and_keeps_json_on_stdout(video, monkeypatch, capsys):
    argv = ["perceptloop", "benchmark", "--source", video, "--backend", "mock", "--narrate"]
    monkeypatch.setattr(sys, "argv", argv)
    assert main() == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["narrated"] == 1
    assert "mock #1 appeared" in captured.err
