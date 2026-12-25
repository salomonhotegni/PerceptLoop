from contextlib import closing
from unittest.mock import Mock

import numpy as np
import pytest

from perceptloop.core import Detection, settings
from perceptloop.episodes import Episodes
from perceptloop.memory import ObjectMemory
from perceptloop.scheduling import Load
from perceptloop.tracking import Track, Tracker

BOX = (0, 0, 32, 32)
LEFT, RIGHT = (0, 0, 16, 32), (16, 0, 32, 32)
BLACK = np.zeros((32, 32, 3), np.uint8)
SHIFT = BLACK.copy()
SHIFT[:9] = 255
A, B = np.eye(2, 672, dtype="<f4")
CFG = settings("cpu", appearance="adaptive")


def observe(m, t, image, items, **kwargs):
    tracks = [Track(i, d.label, d.box, d.confidence, True, True, 0, 0, 0, d.box) for i, d in items]
    m.update(t, image, tracks, True, detections=[d for _, d in items], **kwargs)


def cup(v=A, box=BOX):
    return Detection(box, "cup", 0.9, Mock(return_value=v.tobytes()))


def test_lazy_restart_and_deletion(tmp_path):
    path = tmp_path / "test.sqlite"
    d = cup()
    with closing(Episodes(path, create=True)) as db:
        m = ObjectMemory(db, CFG)
        for t in range(3):
            observe(m, t, BLACK, [(1, d)])
        d.embedding.assert_called_once()
        oid = m.links[1]
    with closing(Episodes(path)) as db:
        m = ObjectMemory(db, CFG)
        observe(m, 0, SHIFT, [(2, d)])
        assert m.links[2] == oid and m.events["deep_verified"] == 1
        assert d.embedding.call_count == 2
        observe(m, 2, SHIFT, [(3, d)])
        assert m.links[3] == oid and d.embedding.call_count == 2
        assert db.forget(oid)
        assert not db.db.execute("SELECT * FROM deep_anchors").fetchall()


@pytest.mark.parametrize("load", [Load(queue_fraction=0.5), Load(free_mib=1), Load(gpu_pct=95)])
def test_pressure_abstains(load):
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, CFG)
        observe(m, 0, BLACK, [(1, cup())])
        d = cup()
        observe(m, 1, SHIFT, [(2, d)], load=load)
        assert m.events["deep_deferred"] == m.events["uncertain"] == 1
        d.embedding.assert_not_called()


@pytest.mark.parametrize("budget,expected", [(0, None), (1, None), (2, 1)])
def test_tie_needs_both_references(budget, expected):
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, settings("cpu", appearance="adaptive", embedding_budget=budget))
        observe(m, 0, BLACK, [(1, cup(box=LEFT)), (2, cup(B, RIGHT))])
        assert m.events["deep_requested"] == budget
        observe(m, 1, BLACK, [(3, cup())])
        assert (m.links[3] == 1) == bool(expected)
        assert m.events["deep_checked"] == int(bool(expected))


def test_rejection_collision_and_expiry():
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, CFG)
        observe(m, 0, BLACK, [(1, cup())])
        observe(m, 1, SHIFT, [(2, cup(B))])
        assert m.events["deep_rejected"] == 1
        observe(m, 2, SHIFT, [(3, cup(box=LEFT)), (4, cup(box=RIGHT))])
        assert 1 not in m.links.values() and m.events["uncertain"] == 3
        db.db.execute("UPDATE deep_anchors SET expires=0")
        observe(m, 3, SHIFT, [(5, cup())])
        assert m.events["deep_unavailable"] == 1 and m.links[5] != 1


def test_person_skip_and_tracker_release():
    d = Detection(BOX, "person", 0.95, Mock())
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, CFG)
        observe(m, 0, BLACK, [(1, d)])
        m.update(1, BLACK, [], False, detections=[d])
        d.embedding.assert_not_called()
        assert not m.links
    tr = Tracker()
    for t in (0, 0.1):
        tr.update(t, [cup()])
        assert all(s.last.embedding is None for s in tr.states)


def test_schema_and_settings():
    for value in (True, -1, 9):
        with pytest.raises(ValueError):
            settings("cpu", embedding_budget=value)
    with closing(Episodes(None, create=True)) as db:
        db.db.execute("CREATE TABLE deep_anchors(a)")
        with pytest.raises(ValueError, match="anchor"):
            ObjectMemory(db, settings("cpu", appearance="adaptive", gallery_size=1))
        assert not db.db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='appearance_samples'"
        ).fetchone()
