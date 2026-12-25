import json
from contextlib import closing
from time import time
from unittest.mock import patch

import numpy as np
import pytest

from perceptloop.calibration import VERSION
from perceptloop.core import settings
from perceptloop.enrollment import LIMIT, corroborated
from perceptloop.episodes import Episodes
from perceptloop.memory import ObjectMemory
from perceptloop.tracking import Track

BOX = (0, 0, 32, 32)
CFG = settings("cpu", robust_memory=True, long_reid_hours=2)


def observe(memory, t, ids=(1,), white=0, confidence=0.93, label="dog"):
    image = np.zeros((32, 32 * max(1, len(ids)), 3), np.uint8)
    image[:white] = 255
    # Tracks of one class on the same box count as one object, so put them side by side.
    boxes = [(32 * k, 0, 32 * k + 32, 32) for k in range(len(ids))]
    tracks = [
        Track(i, label, box, confidence, True, True, 0, 0, 0, box)
        for i, box in zip(ids, boxes, strict=True)
    ]
    memory.update(t, image, tracks, True)


def enroll(memory):
    for i in range(3):
        observe(memory, i)
    observe(memory, 3, white=12, confidence=0.45)


@pytest.mark.parametrize("fast", [False, True])
def test_return_across_restart_and_evidence_cascade(tmp_path, fast):
    p = tmp_path / "test.sqlite"
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(dict(version=VERSION, counts=[[0, 5], [1, 3], [2, 1], [9, 0]])))
    cfg = settings(
        "cpu",
        robust_memory=True,
        long_reid_hours=2,
        match_calibration=str(path),
        fast_retrieval=fast,
    )
    with (
        closing(Episodes(p, create=True)) as db,
        patch("perceptloop.memory.time", return_value=time() - 3600),
    ):
        m = ObjectMemory(db, cfg)
        enroll(m)
        assert db.db.execute("SELECT count(*) FROM identity_views").fetchone()[0] == 3
    with closing(Episodes(p)) as db:
        m = ObjectMemory(db, cfg)
        observe(m, 0, (2,))
        assert m.links[2] == 1 and m.events["history_recovered"] == 1
        event = db.recent(1, history=True)[0]
        assert event["kind"] == "long_return" and event["match_decision"] == "accepted"
        assert event["corroborating_similarity"] == event["similarity"] == 1
        assert m.last_events[0]["view_count"] == 3
        assert db.db.execute("SELECT count(*) FROM identity_views").fetchone()[0] == 3
        db.forget(1)
        for table in ["identity_views", "identity_recoveries", "match_decisions"]:
            assert not db.db.execute(f"SELECT * FROM {table}").fetchall()


@pytest.mark.parametrize("age,confidence", [(10, 0.9), (8000, 0.9), (120, 0.74)])
def test_age_and_confidence_gates(age, confidence):
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, CFG)
        enroll(m)
        observe(m, age, (2,), confidence=confidence)
        # After a short absence the views of this session are enough.
        assert (m.links[2] == 1) == (age <= CFG.reid_seconds)
        assert not m.events["history_recovered"]


def test_expiry_duplicate_and_skipped_frames():
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, CFG)
        observe(m, 0)
        observe(m, 0)
        observe(m, 1)
        assert db.db.execute("SELECT count(*) FROM identity_views").fetchone()[0] == 2
        observe(m, 2)
        observe(m, 3, confidence=0.4)
        m.update(4, np.zeros((32, 32, 3), np.uint8), [], False)
        db.db.execute("UPDATE identity_views SET expires=0 WHERE source_s=0")
        observe(m, 40, (2,))
        assert m.links[2] != 1


def test_proposals_cannot_share_or_steal_identity():
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, CFG)
        enroll(m)
        observe(m, 100, (2, 3))
        assert 1 not in m.links.values() and m.events["uncertain"] == 2
        assert not m.events["history_recovered"]
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, CFG)
        enroll(m)
        observe(m, 100, (1, 2))
        assert m.links[1] == 1 and m.links[2] != 1


def test_capacity_and_person_exclusion():
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, CFG)
        observe(m, 0, label="person")
        assert not m.links
        for t in range(2 * LIMIT):
            observe(m, t + 1, white=t % 10)
        rows = db.db.execute("SELECT length(vector) FROM identity_views").fetchall()
        assert len(rows) == LIMIT and all(r[0] == 256 for r in rows)


def test_bound_events_and_expire_parent():
    with closing(Episodes(None, create=True)) as db:
        cfg = settings("cpu", robust_memory=True, long_reid_hours=2, history_capacity=1)
        m = ObjectMemory(db, cfg)
        enroll(m)
        observe(m, 100, (2,))
        assert db.recent(1, history=True)[0]["view_count"] == 3
        observe(m, 101, (2,))
        assert not db.db.execute("SELECT * FROM identity_recoveries").fetchall()
        assert db.db.execute("SELECT count(*) FROM identity_views").fetchone()[0] == 4
        db.purge(time() + cfg.retention_hours * 3600 + 10)
        assert not db.db.execute("SELECT * FROM identity_views").fetchall()


def test_older_agreement_survives_appearance_drift():
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, CFG)
        for i in range(3):
            observe(m, i, white=i)
        observe(m, 3, white=12)
        observe(m, 100, (2,))
        assert m.links[2] == 1
        assert m.events["history_recovered"] == 1
        assert m.last_events[-1]["corroborating_similarity"] > 0.94


def test_uncovered_and_competing_diagnostics(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from identity_study import diagnose

    assert diagnose({"covered": False}) == "uncovered"
    row = dict(
        covered=True,
        positive=True,
        linked=False,
        hits=15,
        query_confidence=0.93,
        reference_confidence=0.9,
        decision=None,
        similarity=0.98,
        runner=0.95,
    )
    assert diagnose(row) == "competing identity"
    assert diagnose(row | {"decision": "low_confidence"}) == "calibration veto"
    assert diagnose(row | {"positive": False}) == "separate"


def test_second_view_margin_and_support():
    ok = [0.97, 0.94, 0.88]
    assert corroborated({1: ok}, []) == (1, 0.97, 0.94)
    assert corroborated({1: ok[:2]}, []) is None
    assert corroborated({1: [0.97, 0.93, 0.92]}, []) is None
    assert corroborated({1: ok, 2: [0.90]}, []) is None
    assert corroborated({1: ok}, [(0.87, 2)]) is None


@pytest.mark.parametrize("fast", [False, True])
def test_calibration_veto_is_final(tmp_path, fast):
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(dict(version=VERSION, counts=[[0, 3], [0, 3], [1, 3], [1, 4]])))
    cfg = settings(
        "cpu",
        robust_memory=True,
        long_reid_hours=2,
        match_calibration=str(path),
        fast_retrieval=fast,
    )
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, cfg)
        enroll(m)
        observe(m, 120, (2,))
        assert m.links[2] != 1 and m.events["match_low_confidence"] == 1
        assert not db.db.execute("SELECT * FROM identity_recoveries").fetchall()


@pytest.mark.parametrize("table", ["identity_views", "identity_recoveries"])
def test_schema_checked_before_creation(table):
    with closing(Episodes(None, create=True)) as db:
        db.db.execute(f"CREATE TABLE {table}(incorrect)")
        with pytest.raises(ValueError, match="Incompatible"):
            ObjectMemory(
                db, settings("cpu", appearance="adaptive", long_reid_hours=1, robust_memory=True)
            )
        assert not db.db.execute("SELECT 1 FROM sqlite_master WHERE name='deep_anchors'").fetchone()


def test_settings_and_legacy_storage():
    for overrides in (
        {"long_reid_hours": 0},
        {"gallery_size": 1},
        {"appearance": "hybrid"},
        {"robust_memory": 1},
    ):
        with pytest.raises(ValueError):
            settings("cpu", **({"long_reid_hours": 2, "robust_memory": True} | overrides))
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, settings("cpu", long_reid_hours=2))
        enroll(m)
        observe(m, 120, (2,))
        assert m.links[2] != 1
        assert not db.db.execute(
            "SELECT 1 FROM sqlite_master WHERE name LIKE 'identity_%'"
        ).fetchone()
