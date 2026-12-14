import cv2
import numpy as np
import pytest

from perceptloop.core import Detection, settings
from perceptloop.flow import Motion, consensus
from perceptloop.scheduling import Load, Scheduler
from perceptloop.tracking import Tracker


def box(x=60):
    return Detection((x, 40, x + 80, 120), "car", 0.9)


def translated(image, dx, dy):
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), image.shape[1::-1])


def test_camera_translation_and_fork():
    image = np.random.default_rng(39).integers(0, 255, (160, 240, 3), dtype=np.uint8)
    tr = Tracker(flow=True)
    tr.prepare(image, 0)
    tr.update(0, [box()])
    nxt = translated(image, 5, 2)
    tr.prepare(nxt, 0.04)
    assert tr.motion.camera == pytest.approx((5, 2), abs=0.4)
    assert tr.motion.local[1] == pytest.approx((5, 2), abs=0.4)
    branch = tr.fork()
    projected = tr.projected_boxes(0.04)
    pred = tr.update(0.04, None)[0]
    assert pred.box == projected[1] == (65, 42, 145, 122)
    assert not pred.observed and pred.misses == 0 and pred.measurement is None
    branch.update(0.04, [Detection(pred.box, "car", 0.9)])
    branch.prepare(translated(image, 10, 4), 0.08)
    assert branch.update(0.08, None)[0].box == (70, 44, 150, 124)
    assert tr.time == 0.04 and tr.motion is None


def test_independent_object_motion_and_camera_fallback():
    tr = Tracker(flow=True)
    tr.update(0, [box(), box(180)])
    tr.motion = Motion((4, 0), {1: (9, 0)}, 20)
    a, b = tr.update(0.04, None)
    assert a.box[0] == 68 and b.box[0] == 184
    assert a.last_confidence == 0.9 and not a.confirmed and a.age_since_seen == 0.04


def test_occlusion_is_bounded():
    for flow, count in [(True, 2), (False, 1)]:
        tr = Tracker(flow=flow)
        for t in (0, 0.05):
            tr.update(t, [box(), box(85)])
        for i in range(3):
            tracks = tr.update(0.1 + i * 0.05, [box()])
        assert len(tracks) == count
        assert tracks[0].observed
        tr.update(0.25, [box()])
        assert len(tr.update(0.3, [box()])) == 1


def test_low_support_respects_spacing_and_long_gaps():
    image = np.zeros((160, 240, 3), np.uint8)
    tr = Tracker(flow=True)
    for t in (0, 0.05):
        tr.prepare(image, t)
        tr.update(t, [box()])
    assert tr.prepare(image, 0.1) and not tr.motion.local
    tr.update(0.1, None)
    assert tr.prepare(image, 0.5) and tr.motion is None
    s = Scheduler(settings("cpu", policy="resource", flow=True, budget_hz=5))
    s.decide(0, 0, image)
    load = Load(flow_uncertain=True)
    assert s.decide(1, 0.1, image, load=load).reason == "defer_budget"
    assert s.decide(2, 0.2, image, load=load).reason == "flow_uncertain"
    with pytest.raises(ValueError):
        settings("cpu", flow=1)


def test_disagreement_rejects_flow():
    assert consensus(np.array([[0, 0], [20, 10], [-5, 12]]), 3) is None


def test_delayed_snapshot_scales_back_to_original_coordinates():
    tr = Tracker(flow=True)
    image = np.random.default_rng(42).integers(0, 255, (384, 768, 3), dtype=np.uint8)
    tr.prepare(image, 0)
    snapshot = tr.fork()
    tr.update(0, None)
    tr.prepare(translated(image, 4, 0), 0.04)
    tr.update(0.04, None)
    snapshot.update(0, [Detection((160, 80, 480, 300), "car", 0.9)])
    snapshot.prepare(translated(image, 8, 0), 0.08)
    assert snapshot.motion.camera == pytest.approx((8, 0), abs=0.5)
    assert snapshot.update(0.08, None)[0].box[0] == 168
    assert not tr.states
