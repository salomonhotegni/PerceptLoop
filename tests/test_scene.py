import json
import sys
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest

from perceptloop.cli import main
from perceptloop.core import settings
from perceptloop.episodes import Episodes
from perceptloop.memory import ObjectMemory
from perceptloop.scene import export, graph, query, relations
from perceptloop.tracking import Track

IMAGE = np.full((64, 96, 3), 120, np.uint8)
BOX = (4, 4, 20, 20)
A = Track(1, "backpack", BOX, 0.92, True, True, 0, 0.0, 1.0, BOX)
B = replace(A, id=2, label="cup", measurement=(30, 30, 50, 50))


def test_spatial_rules_and_update_boundary():
    assert relations(BOX, (20, 20, 40, 40)) == ["left of", "above"]
    assert relations(BOX, (0, 0, 30, 30)) == ["inside"]
    assert relations(BOX, (5, 5, 15, 15)) == ["contains"]
    assert relations(BOX, (10, 10, 30, 30)) == ["overlaps"]
    event = dict(session="a", source_s=3, at_utc=7)
    with pytest.raises(ValueError):
        graph([event, event | dict(session="b")])


def test_graph_and_time_filters(tmp_path):
    path = tmp_path / "test.sqlite"
    with closing(Episodes(path, create=True)) as db:
        m = ObjectMemory(db, settings("cpu"))
        m.update(
            0, IMAGE, [A, B, replace(A, id=3, label="person", measurement=(68, 0, 95, 60))], True
        )
        m.update(1, IMAGE, [replace(A, measurement=(55, 5, 75, 25)), B], True)
        sid = db.session
    with closing(Episodes(path, readonly=True)) as db:
        scene = query(db, session=sid, at=0.5)[0]
        assert len(scene["nodes"]) == 2 and scene["edges"][0]["relations"] == ["left of", "above"]
        assert query(db, kind="moved")[0]["source_s"] == 1
        assert query(db, session="other") == []
        with pytest.raises(ValueError):
            query(db, at=0.5)
        with pytest.raises(ValueError):
            query(db, question="delete object")
        node = query(db, question="Where was my backpack last seen?")[0]["nodes"][0]
        assert "right of" in node["answer"] and node["confidence"] == 0.92
        assert not query(db, label="person")
        assert "descriptor" not in json.dumps(scene)


def test_negative_evidence_and_recovery():
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, settings("cpu"))
        m.update(0, IMAGE, [A], True)
        ghost = replace(A, observed=False, measurement=None, misses=2)
        m.update(0.1, IMAGE, [ghost], False)
        m.update(0.2, IMAGE, [ghost], True, roi=(0, 0, 60, 60))
        m.update(0.3, IMAGE, [ghost], True)
        assert not query(db, kind="missing")
        m.update(0.4, IMAGE, [ghost], True)
        m.update(0.5, IMAGE, [ghost], True)
        missing = query(db, kind="missing", limit=10)
        assert len(missing) == 1 and not missing[0]["nodes"]
        assert query(db, label="backpack")[0]["source_s"] == 0
        assert db.recent(1)[0]["hits"] == 1
        m.update(0.6, IMAGE, [A], True)
        assert query(db, kind="recovered")[0]["source_s"] == 0.6


@pytest.mark.parametrize(
    ("hours", "hits", "confidence", "linked"),
    [(0, 3, 0.9, False), (2, 2, 0.9, False), (2, 3, 0.6, False), (2, 3, 0.9, True)],
)
def test_long_gap_restart(tmp_path, monkeypatch, hours, hits, confidence, linked):
    path = tmp_path / "test.sqlite"
    cfg = settings("cpu", long_reid_hours=hours)
    with closing(Episodes(path, create=True)) as db:
        m = ObjectMemory(db, cfg)
        for t in range(hits):
            m.update(t, IMAGE, [A], True)
        now = db.recent(1)[0]["last_utc"]
        first = m.links[1]
    monkeypatch.setattr("perceptloop.memory.time", lambda: now + 3600)
    with closing(Episodes(path)) as db:
        m = ObjectMemory(db, cfg)
        m.update(0, IMAGE, [replace(A, last_confidence=confidence)], True)
        assert (first == m.links[1]) == linked
        assert bool(query(db, kind="long_return")) == linked
        assert len(query(db, limit=10)) == hits + 1


def test_expiry_forget_and_safe_export(tmp_path, monkeypatch):
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, settings("cpu", retention_hours=1))
        m.update(0, IMAGE, [A, replace(B, label="</script><script>bad")], True)
        path = tmp_path / "report.html"
        export(query(db), path)
        assert "</script><script>bad" not in path.read_text(encoding="utf-8")
        with pytest.raises(FileExistsError):
            export([], path)
        assert db.forget(m.links[1])
        assert query(db)[0]["edges"] == [] and not query(db, label="backpack")
        now = db.recent(1)[0]["last_utc"]
        monkeypatch.setattr("perceptloop.scene.time", lambda: now + 3601)
        assert query(db) == []


def test_cli_readonly(tmp_path, monkeypatch, capsys):
    path = tmp_path / "scene.sqlite"
    with closing(Episodes(path, create=True)) as db:
        ObjectMemory(db, settings("cpu")).update(0, IMAGE, [A, B], True)
    before = path.read_bytes()
    monkeypatch.setattr(sys, "argv", ["perceptloop", "scene", "--db", str(path), "--label", "cup"])
    assert main() == 0
    assert len(json.loads(capsys.readouterr().out)[0]["edges"]) == 1
    assert path.read_bytes() == before
