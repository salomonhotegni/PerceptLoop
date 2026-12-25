from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from perceptloop.core import settings
from perceptloop.episodes import Episodes
from perceptloop.memory import ObjectMemory
from perceptloop.tracking import Track

BOX = (0, 0, 32, 32)
TRACK = Track(1, "cup", BOX, 0.95, True, True, 0, 0, 1, BOX)


def view(width):
    image = np.zeros((32, 32, 3), np.uint8)
    image[:, :width] = 255
    return image


def halves(ids):
    """Two tracks side by side. On the same box they would count as one object."""
    boxes = [(0, 0, 16, 32), (16, 0, 32, 32)]
    return [replace(TRACK, id=i, box=b, measurement=b) for i, b in zip(ids, boxes, strict=False)]


def count(store):
    return store.db.execute("SELECT COUNT(*) FROM appearance_samples").fetchone()[0]


@pytest.mark.parametrize(("size", "match"), [(0, False), (1, False), (4, True)])
def test_older_view_after_restart(tmp_path, monkeypatch, size, match):
    path = tmp_path / "restart.sqlite"
    cfg = settings("cpu", gallery_size=size, long_reid_hours=2)
    with closing(Episodes(path, create=True)) as db:
        m = ObjectMemory(db, cfg)
        for t, width in enumerate([0, 8, 16]):
            m.update(t, view(width), [TRACK], True)
        oid = m.links[1]
        now = db.recent(1)[0]["last_utc"]
        if size:
            assert count(db) == min(size, 3)
    monkeypatch.setattr("perceptloop.memory.time", lambda: now + 3600)
    with closing(Episodes(path)) as db:
        m = ObjectMemory(db, cfg)
        m.update(0, view(0), [replace(TRACK, id=2)], True)
        assert (m.links[2] == oid) == match
        if match:
            assert m.last_events[0]["kind"] == "long_return"
            assert count(db) == 3
            assert db.forget(oid)
            assert not count(db)


def test_merge_quality_exclusions_and_pruning(tmp_path):
    path = tmp_path / "memory.sqlite"
    with closing(Episodes(path, create=True)) as db:
        m = ObjectMemory(db, settings("cpu", gallery_size=2))
        m.update(0, view(0), [replace(TRACK, label="person")], True)
        m.update(0.1, view(0), [replace(TRACK, last_confidence=0.6)], True)
        assert count(db) == 0
        for t in range(1, 12):
            m.update(t, view(0), [TRACK], True)
        assert count(db) == 1
        assert m.gallery.samples(m.links[1], 0)[0]["support"] == 8
        m.update(12, view(10), [TRACK], False)
        assert count(db) == 1
        for t, width in enumerate([8, 16, 24], 13):
            m.update(t, view(width), [TRACK], True)
            assert count(db) == 2
        assert not m.gallery.samples(m.links[1], 1e12)
    with closing(Episodes(path)) as db:
        m = ObjectMemory(db, settings("cpu", gallery_size=1))
        assert count(db) == 1
        m.gallery.purge(1e12)
        assert count(db) == 0


def test_same_class_ties_and_competing_claims():
    for references, arrivals in [(2, 1), (1, 2)]:
        with closing(Episodes(None, create=True)) as db:
            m = ObjectMemory(db, settings("cpu", gallery_size=4, long_reid_hours=2))
            for t in range(3):
                m.update(t, view(0), halves(range(references)), True)
            old = set(m.links.values())
            m.update(4, view(0), [], True)
            m.update(3600, view(0), halves(range(5, 5 + arrivals)), True)
            assert old.isdisjoint(m.links.values())
            assert m.events["uncertain"] == arrivals and count(db) == references


def test_compatibility_and_foreign_table(tmp_path):
    with closing(Episodes(tmp_path / "db.sqlite", create=True)) as db:
        ObjectMemory(db, settings("cpu"))
        assert not db.db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='appearance_samples'"
        ).fetchone()
        db.db.execute("CREATE TABLE appearance_samples(unrelated INTEGER)")
        with pytest.raises(ValueError, match="Incompatible"):
            ObjectMemory(db, settings("cpu", gallery_size=3))
    for arg in [
        dict(gallery_size=9),
        dict(gallery_size=True),
        dict(gallery_threshold=float("nan")),
    ]:
        with pytest.raises(ValueError):
            settings("cpu", **arg)


def test_calibration_prefers_safety_then_recall(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from gallery_study import choose

    assert (
        choose(
            [
                dict(false_merges=fp, correct=tp, threshold=t)
                for fp, tp, t in [(1, 5, 0.80), (0, 3, 0.84), (0, 3, 0.88), (0, 2, 0.92)]
            ]
        )
        == 0.88
    )
