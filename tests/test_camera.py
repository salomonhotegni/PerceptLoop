"""Camera motion, and the places it carries along."""

import json

import cv2
import numpy as np
import pytest

from perceptloop.camera import Camera, Move
from perceptloop.core import Detection, settings
from perceptloop.pipeline import run
from perceptloop.tracking import Tracker

BOX = (300.0, 200.0, 340.0, 240.0)


@pytest.fixture(scope="module")
def wall():
    """A textured wall, larger than the view."""
    noise = np.random.default_rng(0).integers(0, 256, (60, 90, 3), np.uint8)
    return cv2.resize(noise, (1440, 960), interpolation=cv2.INTER_CUBIC)


def look(wall, x=0.0, y=0.0, zoom=1.0, turn=0.0):
    """A 640x480 view of the wall, and the matrix that takes the wall into it."""
    matrix = cv2.getRotationMatrix2D((720, 480), turn, zoom)
    matrix[:, 2] += (320 - 720 - x, 240 - 480 - y)
    return cv2.warpAffine(wall, matrix, (640, 480), flags=cv2.INTER_AREA), matrix


def follow(views):
    """Where the box of the first view is in the last one, and how many moves were reported."""
    camera, place, moves = Camera(), BOX, 0
    for image, _ in views:
        if move := camera.update(image):
            place, moves = move.box(place), moves + 1
    return place, moves


@pytest.mark.parametrize(
    "path",
    [
        dict(x=lambda i: 5 * i),
        dict(x=lambda i: 0.5 * i, y=lambda i: -0.3 * i),  # A pan too slow for single frames.
        dict(zoom=lambda i: 1.01**i),
        dict(turn=lambda i: 0.4 * i, x=lambda i: 2 * i),
    ],
)
def test_a_place_follows_the_camera(wall, path):
    views = [look(wall, **{k: f(i) for k, f in path.items()}) for i in range(30)]
    place, moves = follow(views)
    first, last = (np.vstack((m, (0, 0, 1))) for m in (views[0][1], views[-1][1]))
    x, y, _ = last @ np.linalg.inv(first) @ (320, 220, 1)
    assert moves
    assert (place[0] + place[2]) / 2 == pytest.approx(x, abs=5)
    assert (place[1] + place[3]) / 2 == pytest.approx(y, abs=5)
    assert place[2] - place[0] == pytest.approx(40 * path.get("zoom", lambda i: 1)(29), rel=0.03)


def test_a_still_camera_reports_nothing(wall):
    """Neither noise nor something that moves through the view counts as camera motion."""
    rng, views = np.random.default_rng(1), []
    for i in range(30):
        image = look(wall)[0].astype(np.int16) + rng.integers(-6, 7, (480, 640, 3))
        image[150:350, 15 * i : 15 * i + 150] = (40, 90, 200)
        views.append((np.clip(image, 0, 255).astype(np.uint8), None))
    assert follow(views) == (BOX, 0)


def test_an_unclear_view_reports_nothing(wall):
    camera, blank = Camera(), np.zeros((480, 640, 3), np.uint8)
    views = [look(wall)[0], blank, blank, look(wall)[0], look(wall)[0][:200, :300], blank[:9, :9]]
    assert [camera.update(image) for image in views] == [None] * 6


def test_a_prediction_follows_the_camera():
    tracker = Tracker()
    for t in (0.0, 0.1):
        tracker.update(t, [Detection((100, 100, 140, 140), "cup", 0.9)])
    track = tracker.update(0.2, None, move=Move(1.5, 0, 30, 0))[0]
    assert track.box == (180, 150, 240, 210) and not track.observed
    # A detection there continues the track, and the size starts from it again.
    track = tracker.update(0.3, [Detection((182, 150, 242, 210), "cup", 0.9)])[0]
    assert track.id == 1 and track.box[2] - track.box[0] == 60


def test_a_run_uses_the_camera_unless_it_is_fixed(tmp_path, wall):
    """The view pans past two equal cups and the detector misses both for a while."""
    wall = wall // 3 + 60
    for x in (700, 860):
        wall[460:500, x : x + 40] = (0, 0, 255)
    views = [look(wall, x=8 * i)[0] for i in range(40)]
    path = tmp_path / "pan.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
    for image in views:
        writer.write(image)
    writer.release()

    class Cups:
        device, precision = "cpu", "fp32"
        index = -1

        def predict(self, image):
            """Both cups at first, then none, then only the one on the right."""
            self.index += 1
            found = [] if 10 <= self.index < 28 else [700, 860] if self.index < 10 else [860]
            left = 400 + 8 * self.index
            return [Detection((x - left, 220, x - left + 40, 260), "cup", 0.9) for x in found]

        def memory(self):
            return {}

    ids = {}
    for fixed in (False, True):
        trace = tmp_path / f"{fixed}.jsonl"
        cfg = settings("cpu", tracking=True, fixed_camera=fixed)
        db = tmp_path / f"{fixed}.sqlite"
        run(str(path), cfg, Cups(), offline=True, headless=True, db=db, trace=trace)
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        cups = [{t["box"][0]: t["object_id"] for t in rows[i]["tracks"]} for i in (9, 39)]
        ids[fixed] = [sorted(c.items()) for c in cups]
    (left, right), (back,) = ids[False]
    assert back[1] == right[1] != left[1]
    (left, right), (back,) = ids[True]
    assert back[1] == left[1]  # It is now where the other one was.
