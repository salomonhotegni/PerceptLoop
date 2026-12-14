from contextlib import closing

import numpy as np
import pytest

from perceptloop.core import Detection, settings
from perceptloop.episodes import Episodes
from perceptloop.inference import detect_region, pool_feature
from perceptloop.memory import ObjectMemory
from perceptloop.scheduling import Load, Scheduler
from perceptloop.tracking import Tracker

IMAGE = np.zeros((180, 320, 3), np.uint8)
BOX = (20, 20, 60, 60)
D = Detection(BOX, "cup", 0.9)


def scheduler(**kwargs):
    s = Scheduler(settings("cpu", policy="resource", **kwargs))
    assert s.decide(0, 0, IMAGE).reason == "initial"
    return s


def test_uncertainty_projection_is_read_only():
    tr = Tracker()
    tr.update(0, [D])
    u = tr.uncertainty_at(0.1)
    assert u > tr.uncertainty_at(0.01)
    assert tr.projected_boxes(0.1)[1] == BOX
    assert tr.uncertainty_at(0.1) == u
    sched = Scheduler(settings("cpu", policy="uncertainty"))
    sched.decide(0, 0, IMAGE)
    assert sched.decide(3, 0.1, IMAGE, uncertainty=u).reason == "uncertainty"
    tr.update(0.1, [D])
    assert tr.uncertainty_at(0.1) < u
    tr.update(0.2, [])
    assert tr.uncertainty_at(0.2) >= 1


@pytest.mark.parametrize(
    ("load", "pressure"),
    [(Load(0.5), "queue"), (Load(free_mib=40), "vram"), (Load(gpu_pct=99), "gpu")],
)
def test_pressure_and_deadline(load, pressure):
    s = scheduler()
    d = s.decide(1, 0.1, IMAGE, uncertainty=1, load=load)
    assert not d.detect and d.reason == "defer_" + pressure and d.demand == "uncertainty"
    assert s.decide(2, 0.5, IMAGE, load=load).reason == "refresh"
    assert scheduler(ablate="pressure").decide(1, 0.1, IMAGE, uncertainty=1, load=load).detect


def test_cost_feedback():
    s = scheduler(compute_ms=250)
    s.observe(50)
    d = s.decide(1, 0.1, IMAGE, "missing")
    assert d.reason == "defer_budget" and d.spacing_ms == 200
    assert s.decide(2, 0.2, IMAGE, "missing").detect
    s.observe(100)
    assert s.cost == 60


def test_projected_region_reveals_stopped_object():
    tr = Tracker()
    cfg = settings("cpu", policy="resource", budget_hz=6)
    with closing(Episodes(None, create=True)) as db:
        memory = ObjectMemory(db, cfg)
        for i in range(5):
            image = IMAGE.copy()
            x = 20 + i * 10
            image[20:60, x : x + 40] = 255
            det = Detection((x, 20, x + 40, 60), "cup", 0.95)
            t = i / 6
            memory.update(t, image, tr.update(t, [det]), True)
        assert memory.check(image) is None
        assert memory.check(image, tr.projected_boxes(t + 0.3)) == "memory_mismatch"


def test_roi_does_not_clear_unseen_working_memory():
    tr = Tracker()
    cfg = settings("cpu", policy="resource", roi=True)
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, cfg)
        for t in (0, 0.1):
            m.update(t, IMAGE, tr.update(t, [D]), True)
        roi = (120, 20, 220, 150)
        m.update(0.2, IMAGE, tr.update(0.2, [], roi), True, roi=roi)
        assert 1 in m.working and m.risk is None
        assert db.recent(1)[0]["hits"] == 1


def test_deadline_overrides_infeasible_target():
    s = scheduler(budget_hz=1, refresh_ms=500)
    d = s.decide(1, 0.5, IMAGE)
    assert d.detect and d.reason == "refresh" and d.gap_ms < d.spacing_ms


@pytest.mark.parametrize("signal", ["uncertainty", "memory", "local", "motion"])
def test_ablation(signal):
    changed = IMAGE.copy()
    if signal == "local":
        changed[20:36, 20:36] = 255
    if signal == "motion":
        changed[:] = 255
    kwargs = {
        "risk": "missing" if signal == "memory" else None,
        "uncertainty": int(signal == "uncertainty"),
    }
    assert scheduler().decide(1, 0.2, changed, **kwargs).detect
    d = scheduler(ablate=signal).decide(1, 0.2, changed, **kwargs)
    if signal == "motion":
        assert d.reason == "local_change"
    else:
        assert not d.detect


def test_roi_full_deadline_and_mapping():
    s = scheduler(roi=True)
    changed = IMAGE.copy()
    changed[60:90, 140:170] = 255
    d = s.decide(1, 0.2, changed)
    assert d.roi and d.detect
    x, y, r, b = d.roi
    assert x <= 140 and y <= 60 and r >= 170 and b >= 90
    assert s.decide(2, 0.5, changed).reason == "refresh"

    class Fake:
        def predict(self, image):
            assert image.shape[:2] == (b - y, r - x)
            return [
                Detection((2, 2, 20, 20), "cup", 0.95, b"feature"),
                Detection((0, 2, 5, 10), "cup", 0.7),
            ]

    assert detect_region(Fake(), changed, d.roi) == [
        Detection((x + 2, y + 2, x + 20, y + 20), "cup", 0.95, b"feature")
    ]


def test_roi_misses_respect_coverage():
    tr = Tracker()
    tr.update(0, [D, Detection((200, 20, 250, 60), "cup", 0.9)])
    tracks = tr.update(0.1, [], (0, 0, 100, 100))
    assert len(tracks) == 1 and tracks[0].id == 2 and tracks[0].misses == 0
    assert not tracks[0].observed


def test_learned_features_and_database_separation():
    grid = np.zeros((672, 4, 4), np.float32)
    grid[1, :, :2] = 2
    grid[2, :, 2:] = 1
    a = pool_feature(grid, (0, 0, 40, 80), (80, 80))
    b = pool_feature(grid, (40, 0, 80, 80), (80, 80))
    assert len(a) == len(b) == 672 * 4
    assert np.frombuffer(a, dtype="<f4") @ np.frombuffer(b, dtype="<f4") == 0
    cfg = settings("cpu", appearance="hybrid")
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, cfg)
        tr = Tracker()
        for start, feature in ((0, a), (2, a), (4, b)):
            det = Detection(BOX, "cup", 0.9, feature)
            for t in (start, start + 0.1):
                m.update(t, IMAGE, tr.update(t, [det]), True, detections=[det])
        assert m.events["reappeared"] == 1 and len(db.recent(10)) == 2
        with pytest.raises(ValueError, match="Incompatible"):
            ObjectMemory(db, settings("cpu"))


@pytest.mark.parametrize(
    "args",
    [
        {"uncertainty": 0},
        {"budget_hz": float("inf")},
        {"min_free_mib": -1},
        {"compute_ms": 0},
        {"roi": True},
        {"appearance": "bad"},
        {"ablate": "bad"},
    ],
)
def test_invalid_settings(args):
    with pytest.raises(ValueError):
        settings("cpu", **args)
