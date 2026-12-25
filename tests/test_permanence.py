import json
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest

from perceptloop.calibration import VERSION
from perceptloop.core import settings
from perceptloop.episodes import Episodes
from perceptloop.memory import ObjectMemory
from perceptloop.tracking import Track

BOX = (0, 0, 32, 32)
CFG = settings("cpu", robust_memory=True, long_reid_hours=2, defer_identity=True)


def observe(memory, t, ids=(1,), confidence=0.96, white=0, detected=True, label="horse"):
    image = np.zeros((32, 32 * max(1, len(ids)), 3), np.uint8)
    image[:white] = 255
    # Tracks of one class on the same box count as one object, so put them side by side.
    boxes = [(32 * k, 0, 32 * k + 32, 32) for k in range(len(ids))]
    tracks = [
        Track(i, label, box, confidence, True, True, 0, 0, 0, box)
        for i, box in zip(ids, boxes, strict=True)
    ]
    memory.update(t, image, tracks, detected)


def enroll(db, cfg=CFG, ids=(1,)):
    memory = ObjectMemory(db, cfg)
    for i in range(3):
        observe(memory, i, ids)
    observe(memory, 3, ())
    return memory


@pytest.mark.parametrize("fast", [True, False])
def test_wait_preserves_history_until_corroborated(tmp_path, fast):
    with closing(Episodes(tmp_path / "scene.sqlite", create=True)) as db:
        m = enroll(db, replace(CFG, fast_retrieval=fast))
        before = m.lifecycle()
        observe(m, 120, (2,), confidence=0.48)
        assert not m.links and not m.last_events and m.lifecycle() == before
        assert m.last_waits[0]["reason"] == "weak_query"
        observe(m, 120.1, (2,), detected=False)
        assert not m.last_waits and m.waiting[2][2] == 1
        observe(m, 120.2, (2,))
        assert m.links == {2: 1} and not m.waiting
        assert m.last_events[0]["kind"] == "long_return"
        assert m.last_events[0]["identity_delay_ms"] == pytest.approx(200)
        assert m.events["identity_reused"] == 1 and m.lifecycle()["views"] == 3


@pytest.mark.parametrize("times", [(120, 120.1, 120.2, 120.3), (120, 121)])
def test_similar_distractor_is_bounded_and_separate(times):
    with closing(Episodes(None, create=True)) as db:
        m = enroll(db)
        for t in times[:-1]:
            observe(m, t, (2,), white=4)
            assert not m.links and m.last_waits[0]["reason"] == "unresolved"
        observe(m, times[-1], (2,), white=4)
        assert m.links[2] != 1 and m.events["identity_new"] == 1
        assert m.last_events[0]["deferred_measurements"] == len(times) - 1
        assert not m.waiting


def test_competing_tracks_never_share_identity():
    with closing(Episodes(None, create=True)) as db:
        m = enroll(db)
        for t in (120, 120.1, 120.2, 120.3):
            observe(m, t, (2, 3))
        assert len(set(m.links.values())) == 2 and 1 not in m.links.values()
        assert m.events["identity_new"] == 2


def test_calibration_veto_survives_retries(tmp_path):
    p = tmp_path / "calibration.json"
    p.write_text(json.dumps(dict(version=VERSION, counts=[[0, 4], [1, 3], [2, 3], [2, 2]])))
    with closing(Episodes(None, create=True)) as db:
        m = enroll(db, replace(CFG, match_calibration=str(p)))
        observe(m, 40, (2,))
        assert m.last_waits[0]["reason"] == "calibration"
        assert m.last_waits[0]["match_confidence"] < 0.8
        observe(m, 41, (2,))
        assert m.links[2] != 1 and m.last_events[-1]["match_decision"] == "low_confidence"
        assert not m.events["identity_reused"]


def test_exit_forget_and_reentry_do_not_keep_a_candidate():
    with closing(Episodes(None, create=True)) as db:
        m = enroll(db)
        observe(m, 40, (2,), 0.5)
        observe(m, 40.1, ())
        assert not m.waiting and m.events["identity_abandoned"] == 1
        observe(m, 41, (3,), 0.5)
        assert db.forget(1)
        observe(m, 41.1, (3,))
        assert m.links[3] != 1 and not m.waiting


def test_no_deferral_without_history_or_for_people_and_legacy():
    with closing(Episodes(None, create=True)) as db:
        m = enroll(db, replace(CFG, defer_identity=False))
        observe(m, 40, (2,), 0.51)
        assert m.links[2] != 1
        m = ObjectMemory(db, CFG)
        observe(m, 50, (3,), 0.51, label="person")
        assert not m.links and not m.waiting
        observe(m, 51, (4,), 0.51, label="cup")
        assert 4 in m.links and not m.waiting


def test_capacity_and_duplicate_timestamps():
    with closing(Episodes(None, create=True)) as db:
        m = enroll(db, replace(CFG, memory_capacity=2))
        observe(m, 50, (2, 3, 4), 0.45)
        assert len(m.waiting) == 2
        observe(m, 50, (2, 3, 4), 0.45)
        assert all(state[2] == 1 for state in m.waiting.values())


def test_settings(tmp_path):
    with pytest.raises(ValueError, match="defer_identity"):
        settings("cpu", defer_identity=True)
    with pytest.raises(ValueError, match="defer_identity"):
        replace(CFG, defer_identity=1)
    p = tmp_path / "config.yaml"
    p.write_text("defer_identity: true\nlong_reid_hours: 2\nrobust_memory: true")
    assert settings("cpu", p).defer_identity
    assert not settings("cpu", p, defer_identity=False).defer_identity


def test_age_and_restart_do_not_bypass_retention(tmp_path, monkeypatch):
    path = tmp_path / "test.sqlite"
    now = 1800000000.0
    monkeypatch.setattr("perceptloop.memory.time", lambda: now)
    cfg = replace(CFG, fast_retrieval=True, retention_hours=1)
    with closing(Episodes(path, create=True)) as store:
        enroll(store, cfg)
    now += 3599
    with closing(Episodes(path)) as store:
        m = ObjectMemory(store, cfg)
        observe(m, 0, (4,), 0.4)
        assert 4 in m.waiting and not m.links
        now += 2
        observe(m, 0.1, (4,))
        assert not m.waiting and m.links[4] != 1
        assert not m.events["long_return"]


def test_separate_competitor_while_waiting_is_reserved():
    with closing(Episodes(None, create=True)) as db:
        m = enroll(db)
        observe(m, 90, (2,), 0.45)
        tracks = [
            Track(i, "horse", box, c, True, True, 0, 0, 0, box)
            for i, c, box in [(2, 0.45, BOX), (3, 0.95, (32, 0, 64, 32))]
        ]
        m.update(90.1, np.zeros((32, 64, 3), np.uint8), tracks, True)
        assert m.links == {3: 1}
        observe(m, 90.2, (2, 3))
        assert m.links[2] != 1 and m.links[3] == 1
        assert not m.waiting


def test_contrast_reports_lost_control_coverage(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from permanence_report import contrast

    item = dict(
        reference="a", query="b", positive=False, covered=True, linked=False, reason="separate"
    )
    before = dict(
        positive_coverage=0, negative_coverage=1, correct=0, false_merges=0, trials=[item]
    )
    after = before | dict(
        negative_coverage=0, trials=[item | dict(covered=False, reason="uncovered")]
    )
    result = contrast(before, after)
    assert result["changes"][0]["after"] == "uncovered"
    assert result["shared"] == {}
    with pytest.raises(ValueError, match="Mismatched"):
        contrast(before, after | dict(trials=[item | dict(query="c")]))


def test_wait_audit_rejects_stale_measurement(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from permanence_report import audit_waits

    report = dict(drained=None, memory_events=dict(identity_deferred=1, identity_reused=1))
    (tmp_path / "test.json").write_text(json.dumps(report))
    path = tmp_path / "test.jsonl"
    row = dict(
        completion=dict(stale=False, source_s=3),
        identity_waits=[dict(reason="weak_query", source_s=3, attempt=1)],
        memory_events=[],
    )
    resolved = dict(memory_events=[dict(deferred_measurements=1, identity_delay_ms=120)])
    path.write_text(json.dumps(row) + "\n" + json.dumps(resolved))
    assert audit_waits(tmp_path, "test")["median_ms"] == 120
    row["completion"]["stale"] = True
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Invalid pending"):
        audit_waits(tmp_path, "test")
