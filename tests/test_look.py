import cv2
import numpy as np
import pytest

from perceptloop import views
from perceptloop.core import Detection
from perceptloop.tracking import Tracker
from perceptloop.views import Looks

BOX = (100, 100, 200, 200)
MOVED = (110, 100, 210, 200)  # Overlaps BOX by 0.82.


def unit(degrees):
    """Two of these are as similar as the cosine of the angle between them."""
    return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))], "<f4")


def follow(second, *, label="book", others=(), confidence=0.9, box=MOVED, **options):
    """Track IDs in a third frame, after two frames that show BOX at 0 degrees."""
    tracker = Tracker(start_confidence=0.5, **options)
    first = [Detection(BOX, label, 0.9), *(Detection(b, label, 0.9) for b in others)]
    for i in range(2):
        tracker.update(i / 30, first, look=lambda _: unit(0))
    found = [Detection(box, label, confidence), *first[1:]]
    tracks = tracker.update(2 / 30, found, look=lambda b: unit(second if b == box else 0))
    return [t.id for t in tracks if t.observed]


def test_track_does_not_jump_to_an_object_that_looks_different():
    assert follow(30) == [1]
    assert follow(60) == [2]


def test_object_that_did_not_move_may_look_different():
    assert follow(90, box=BOX) == [1]
    assert follow(90, box=(103, 100, 203, 200)) == [1]


def test_limit_is_stricter_next_to_another_object_of_the_class():
    assert follow(45) == [1]
    assert follow(45, others=[(150, 100, 250, 200)]) == [2, 3]
    assert follow(45, others=[(300, 100, 400, 200)]) == [1, 2]


def test_weak_detection_that_looks_different_does_not_continue_a_track():
    assert follow(30, confidence=0.2) == [1]
    assert follow(60, confidence=0.2) == []


@pytest.mark.parametrize("label", ["person", " Person ", "face"])
def test_people_are_never_compared_by_look(label):
    seen = []

    def look(box):
        seen.append(box)
        return unit(90 * len(seen))

    tracker = Tracker()
    for i in range(3):
        tracks = tracker.update(i / 30, [Detection(BOX, label, 0.9)], look=look)
    assert [t.id for t in tracks] == [1] and not seen


def test_box_without_a_look_is_matched_by_overlap():
    tracker = Tracker()
    for i, look in enumerate((lambda _: None, lambda _: unit(0), lambda _: None)):
        tracks = tracker.update(i / 30, [Detection(BOX, "book", 0.9)], look=look)
    assert [t.id for t in tracks] == [1]


def test_look_follows_slow_changes_and_survives_a_fork():
    tracker = Tracker()
    for i in range(60):
        tracks = tracker.update(
            i / 30, [Detection(BOX, "book", 0.9)], look=lambda _, i=i: unit(3 * i)
        )
    assert [t.id for t in tracks] == [1]
    found = [Detection(MOVED, "book", 0.9)]
    assert [t.id for t in tracker.fork().update(2.0, found, look=lambda _: unit(0))][-1] == 2


def test_looks_are_computed_once_per_box(monkeypatch):
    calls = []
    monkeypatch.setattr(views, "view", lambda patch: calls.append(patch.shape) or unit(0))
    looks = Looks(np.zeros((300, 300, 3), np.uint8))
    assert looks.view(BOX) is looks.view(BOX)
    assert looks.patch(BOX) is looks.patch(BOX)
    assert looks.view((0, 0, 4, 40)) is None
    assert calls == [(32, 32, 3)]


@pytest.mark.parametrize("fixed_camera, tracks", [(False, 2), (True, 1)])
def test_run_keeps_two_objects_apart_when_one_covers_the_other(tmp_path, fixed_camera, tracks):
    """A blue book is laid on a red one. Both boxes are the same size and overlap by half.

    With a fixed camera, the ID belongs to the place, so the check is off.
    """
    from zlib import crc32

    from perceptloop.core import settings
    from perceptloop.pipeline import run

    rng = np.random.default_rng(0)
    noise = rng.integers(0, 40, (240, 320, 3), np.uint8)
    path, found = tmp_path / "books.avi", {}
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 10, (320, 240))
    for i in range(30):
        image = noise.copy()
        image[80:180, 80:180] = (20, 20, 220)
        boxes = [(80, 80, 180, 180)]
        if i >= 15:
            image[80:180, 110:210] = (220, 40, 20)
            boxes = [(110, 80, 210, 180)]
        writer.write(image)
        found[i] = [Detection(b, "book", 0.9) for b in boxes]
    writer.release()
    capture, by_image = cv2.VideoCapture(str(path)), {}
    for i in range(30):
        by_image[crc32(capture.read()[1])] = found[i]
    capture.release()

    class Fake:
        device, precision = "cpu", "fp32"

        def predict(self, image):
            return by_image[crc32(image)]

        def memory(self):
            return {}

    cfg = settings("cpu", policy="memory", keep_confidence=0.1, fixed_camera=fixed_camera)
    result = run(str(path), cfg, Fake(), offline=True, headless=True, db=tmp_path / "memory.sqlite")
    assert result["tracks_created"] == tracks
