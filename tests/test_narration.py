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


def track(tid, label="cup", confirmed=True, box=(0, 0, 10, 10)):
    return Track(tid, label, box, 0.9, True, confirmed, 0, 0.0, 1.0, box)


def event(kind, oid=3, tid=7):
    return dict(kind=kind, track_id=tid, object_id=oid)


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
    narrator.update(2.4, [track(1), track(2, "orange")], None)
    assert not out.getvalue()
    narrator.update(2.5, [track(1), track(2, "orange")], None)
    narrator.update(3.5, [track(2, "orange")], None)
    narrator.update(5.5, [track(2, "orange")], None)
    assert out.getvalue().splitlines() == [
        "    0.5 s  cup #1 appeared",
        "    0.5 s  orange #2 appeared",
        "    3.5 s  cup #1 is no longer seen",
    ]
    assert narrator.lines == 3


def test_memory_events_are_said_once_they_last():
    out = io.StringIO()
    narrator = Narrator(out, live=False, settle=2.0)
    bear, away = [track(7, "teddy bear")], [track(7, "teddy bear", box=(50, 0, 60, 10))]
    narrator.update(1.0, bear, [event("appeared")])
    narrator.update(3.0, bear, [event("seen")])
    # A short gap is not said, and one departure gives one line.
    narrator.update(4.0, [], [event("missing")])
    narrator.update(5.0, bear, [event("recovered")])
    narrator.update(9.0, away, [event("moved")])
    narrator.update(11.0, away, [event("seen")])
    narrator.update(12.0, [], [event("missing")])
    narrator.update(12.5, [], [event("track_lost")])
    narrator.update(15.0, [], [])
    narrator.update(20.0, [track(9, "teddy bear")], [event("reappeared", tid=9)])
    narrator.update(23.0, [], [dict(kind="moved")])
    assert out.getvalue().splitlines() == [
        "    1.0 s  teddy bear #3 appeared",
        "    9.0 s  teddy bear #3 moved",
        "   12.0 s  teddy bear #3 is no longer seen",
        "   20.0 s  teddy bear #3 reappeared",
    ]


def test_a_flicker_is_not_said_and_a_later_arrival_is_new():
    out = io.StringIO()
    narrator = Narrator(out, live=False, settle=2.0)
    cup = [track(7)]
    narrator.update(1.0, cup, [event("uncertain")])
    narrator.update(1.5, [], [event("track_lost")])
    narrator.update(5.0, [], [])
    assert not out.getvalue()
    narrator.update(6.0, cup, [event("reappeared")])
    narrator.update(6.5, cup, [event("seen")])
    narrator.close()
    assert out.getvalue().splitlines() == ["    6.0 s  cup #3 appeared"]


def test_zero_seconds_says_each_change_at_once():
    out = io.StringIO()
    narrator = Narrator(out, live=False, settle=0)
    narrator.update(1.0, [track(7)], [event("appeared")])
    narrator.update(1.1, [], [event("missing")])
    assert len(out.getvalue().splitlines()) == 2


def test_live_lines_use_the_clock():
    out = io.StringIO()
    Narrator(out, live=True, settle=0).update(0.0, [track(1)], None)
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
    assert "mock #" in lines[0] and "appeared" in lines[0]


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
