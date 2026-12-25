import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from perceptloop.core import settings
from perceptloop.episodes import Episodes
from perceptloop.memory import ObjectMemory
from perceptloop.scheduling import Scheduler
from perceptloop.tracking import Track

BOX = (3, 3, 23, 23)
TRACK = Track(1, "cup", BOX, 0.9, True, True, 0, 0.0, 2.0, BOX)
ASIDE = replace(TRACK, box=(33, 3, 53, 23), measurement=(33, 3, 53, 23))
GREEN = np.full((64, 64, 3), (0, 255, 0), np.uint8)
BLUE = np.full((64, 64, 3), (255, 0, 0), np.uint8)


@pytest.fixture
def store():
    with closing(Episodes(None, create=True)) as db:
        yield db


def test_restart_and_deletion(tmp_path):
    path = tmp_path / "test.sqlite"
    with closing(Episodes(path, create=True)) as db:
        memory = ObjectMemory(db, settings("cpu"))
        memory.update(12, GREEN, [TRACK], True)
        original = memory.links[1]
        session = db.session
    with closing(Episodes(path, create=True)) as db:
        memory = ObjectMemory(db, settings("cpu"))
        memory.update(0, GREEN, [replace(TRACK, id=55)], True)
        assert session != db.session and memory.links[55] == original
        assert db.recent(5, label="cup")[0]["hits"] == 2
        assert db.recent(1, history=True)[0]["kind"] == "reappeared"
        assert not db.recent(10, label="dog")
        assert db.forget(original)
        assert not db.recent(10) and not db.recent(10, history=True)
        assert not db.forget(original)


def test_prediction_miss_and_loss(store):
    memory = ObjectMemory(store, settings("cpu"))
    memory.update(0, GREEN, [TRACK], True)
    ghost = replace(TRACK, observed=False, measurement=None)
    memory.update(0.1, BLUE, [ghost], False)
    memory.update(0.2, BLUE, [ghost], True)
    assert store.recent(1)[0]["hits"] == 1
    assert memory.risk == "missing"
    memory.update(0.3, BLUE, [], True)
    obj = store.recent(1)[0]
    assert obj["source_s"] == 0 and obj["status"] == "track_lost"
    event = store.recent(1, history=True)[0]
    assert event["kind"] == "track_lost" and event["box"] is None
    assert not memory.links


def test_fixed_camera_keeps_the_identity_of_a_place(store):
    weak = replace(TRACK, last_confidence=0.4)
    tight = replace(weak, id=2, measurement=(3, 3, 23, 19))
    changed = GREEN.copy()
    changed[:9] = BLUE[:9]  # Too different to be recognized by its looks.
    for fixed, kinds in ((False, ["uncertain"]), (True, ["reappeared"])):
        m = ObjectMemory(store, settings("cpu", fixed_camera=fixed))
        m.update(0, GREEN, [TRACK], True)
        first = m.links[1]
        m.update(1, GREEN, [], True)
        m.update(5, changed, [tight], True)
        assert [e["kind"] for e in m.last_events] == kinds
        assert (m.links[2] == first) == fixed
        store.db.execute("DELETE FROM objects")


@pytest.mark.parametrize(
    "image,track,t",
    [
        (BLUE, TRACK, 2),  # Another color.
        (GREEN, replace(TRACK, label="dog"), 2),
        (GREEN, replace(TRACK, measurement=(40, 40, 60, 60), last_confidence=0.4), 2),
        (GREEN, replace(TRACK, last_confidence=0.4), 40),  # Too long ago.
    ],
)
def test_fixed_camera_does_not_join_other_objects(store, image, track, t):
    m = ObjectMemory(store, settings("cpu", fixed_camera=True))
    m.views = None  # Test the rule for places alone.
    m.update(0, GREEN, [TRACK], True)
    first = m.links[1]
    m.update(1, GREEN, [], True)
    m.update(t, image, [replace(track, id=2)], True)
    assert m.links[2] != first


def test_fixed_camera_does_not_take_a_linked_object(store):
    m = ObjectMemory(store, settings("cpu", fixed_camera=True))
    m.update(0, GREEN, [TRACK], True)
    m.update(1, GREEN, [TRACK, replace(ASIDE, id=2)], True)
    assert m.links[1] != m.links[2]


def moved(dx, tid=2, width=20, **changes):
    box = (3 + dx, 3, 3 + dx + width, 23)
    return replace(TRACK, id=tid, box=box, measurement=box, last_confidence=0.4, **changes)


@pytest.mark.parametrize(
    "fixed,track,t,joined",
    [
        (True, moved(18), 1.5, True),
        (True, moved(24), 1.5, False),  # Too far for its size.
        (True, moved(18), 3.5, False),  # Lost for too long to have moved.
        (True, moved(18, label="dog"), 1.5, False),
        (True, moved(10, width=5), 1.5, False),  # Another size.
        (False, moved(18), 1.5, False),
    ],
)
def test_fixed_camera_follows_an_object_that_moved(store, fixed, track, t, joined):
    m = ObjectMemory(store, settings("cpu", fixed_camera=fixed))
    m.views = None  # Test the rule for places alone.
    m.update(0, GREEN, [TRACK], True)
    first = m.links[1]
    m.update(1, GREEN, [], True)
    m.update(t, GREEN, [track], True)
    assert (m.links[2] == first) == joined


def test_fixed_camera_does_not_guess_between_two_lost_objects(store):
    m = ObjectMemory(store, settings("cpu", fixed_camera=True))
    m.update(0, GREEN, [TRACK, replace(ASIDE, id=5)], True)
    old = set(m.links.values())
    m.update(1, GREEN, [], True)
    m.update(1.5, GREEN, [moved(14)], True)  # Between them.
    assert m.links[2] not in old


@pytest.mark.parametrize("box", [(3, 3, 23, 19), (8, 8, 16, 16)])  # Overlapping, inside.
def test_two_tracks_on_one_object_share_its_identity(store, box):
    m = ObjectMemory(store, settings("cpu"))
    double = replace(TRACK, id=2, box=box, measurement=box, last_confidence=0.5)
    m.update(0, GREEN, [double, TRACK], True)  # The stronger track gets the identity.
    first = m.links[1]
    assert set(m.links) == {1} and m.events["duplicate_skips"] == 1
    hidden = replace(TRACK, observed=False, misses=1, measurement=None)
    m.update(0.1, GREEN, [hidden, double], True)
    assert set(m.links) == {1}
    # Once the first track is gone, the second continues its identity.
    m.update(0.2, GREEN, [double], True)
    assert m.links == {2: first}
    assert [e["kind"] for e in m.last_events] == ["track_lost", "reappeared"]
    assert len(store.recent(10)) == 1


def test_overlapping_tracks_of_two_classes_stay_separate(store):
    m = ObjectMemory(store, settings("cpu"))
    m.update(
        0, GREEN, [TRACK, replace(TRACK, id=2, label="bowl", measurement=(3, 3, 23, 19))], True
    )
    assert len(set(m.links.values())) == 2


def test_ambiguous_gallery(store):
    m = ObjectMemory(store, settings("cpu"))
    m.update(0, GREEN, [TRACK, replace(ASIDE, id=2)], True)
    old = set(m.links.values())
    m.update(1, GREEN, [], True)
    m.update(2, GREEN, [replace(TRACK, id=3)], True)
    assert m.links[3] not in old
    assert m.last_events[0]["kind"] == "uncertain"


def test_competing_claims(store):
    m = ObjectMemory(store, settings("cpu"))
    m.update(0, GREEN, [TRACK], True)
    oid = m.links[1]
    m.update(1, GREEN, [], True)
    m.update(2, GREEN, [replace(TRACK, id=2), replace(ASIDE, id=3)], True)
    assert oid not in m.links.values() and len(set(m.links.values())) == 2
    assert m.events["uncertain"] == 2


@pytest.mark.parametrize("options", [dict(), dict(gallery_size=2)])
def test_class_and_confidence_gates(store, options):
    m = ObjectMemory(store, settings("cpu", **options))
    m.update(0, GREEN, [TRACK], True)
    oid = m.links[1]
    m.update(1, GREEN, [], True)
    m.update(2, GREEN, [replace(TRACK, id=2, label="bottle")], True)
    assert m.links[2] != oid
    # Only the stored descriptors need a sure detection.
    m.update(3, GREEN, [replace(TRACK, id=3, last_confidence=0.46)], True)
    assert (m.links[3] == oid) == (not options)


def test_no_person_or_unconfirmed_memory(store):
    m = ObjectMemory(store, settings("cpu"))
    m.update(
        0, GREEN, [replace(TRACK, label="person"), replace(TRACK, id=2, confirmed=False)], True
    )
    assert not store.recent(1) and not m.working


def test_competing_labels(store):
    m = ObjectMemory(store, settings("cpu"))
    weaker = replace(TRACK, id=2, label="mug", last_confidence=0.51)
    m.update(0, GREEN, [weaker, TRACK], True)
    assert m.events["conflict_skips"] == 1
    assert [r["label"] for r in store.recent(10)] == ["cup"]


def test_expiration(store, monkeypatch):
    cfg = settings("cpu", reid_seconds=2, retention_hours=1)
    m = ObjectMemory(store, cfg)
    m.update(0, GREEN, [TRACK], True)
    oid = m.links[1]
    m.update(1, GREEN, [], True)
    m.update(4, GREEN, [replace(TRACK, id=2)], True)
    assert m.links[2] != oid and len(store.recent(10)) == 2
    future = store.recent(1)[0]["last_utc"] + 3601
    monkeypatch.setattr("perceptloop.episodes.time", lambda: future)
    assert store.recent(5) == []
    monkeypatch.setattr("perceptloop.memory.time", lambda: future)
    m.update(5, GREEN, [], True)
    assert store.db.execute("SELECT COUNT(*) FROM objects").fetchone()[0] == 0
    assert store.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0


def test_caps_and_authoritative_measurement(store):
    m = ObjectMemory(store, settings("cpu", memory_capacity=1, history_capacity=2))
    m.update(0, GREEN, [TRACK, replace(ASIDE, id=2)], True)
    assert m.events["capacity_skips"] == 1
    for i in range(1, 6):
        m.update(i, GREEN, [replace(TRACK, box=(0, 0, 50, 50))], True)
    assert store.recent(1)[0]["box"] == list(BOX)
    assert len(store.recent(10, history=True)) == 2
    m.update(6, GREEN, [], True)
    m.update(7, BLUE, [replace(TRACK, id=3)], True)
    assert len(store.recent(10)) == 1 and store.recent(1)[0]["id"] == m.links[3]


def test_region_disagreement_and_replacement(store):
    cfg = settings("cpu", policy="memory")
    m = ObjectMemory(store, cfg)
    scheduler = Scheduler(cfg)
    scheduler.decide(0, 0, GREEN)
    m.update(0, GREEN, [TRACK], True)
    old = m.links[1]
    assert m.check(GREEN) is None
    decision = scheduler.decide(1, 0.1, BLUE, m.check(BLUE))
    assert decision.reason == "memory_mismatch"
    m.update(0.1, BLUE, [TRACK], True)
    assert old != m.links[1] and m.events["track_lost"] == 1


def test_memory_trigger_without_grayscale_motion(store):
    # These very different BGR colors both map to gray 150.
    magenta = np.full_like(GREEN, (255, 76, 255))
    cfg = settings("cpu", policy="memory")
    memory = ObjectMemory(store, cfg)
    memory.update(0, GREEN, [TRACK], True)
    scheduler = Scheduler(cfg)
    scheduler.decide(0, 0, GREEN)
    assert not scheduler.decide(1, 0.1, magenta).detect
    d = scheduler.decide(2, 0.2, magenta, memory.check(magenta))
    assert d.detect and d.motion == 0 and d.reason == "memory_mismatch"


def test_recall_and_forget_cli(tmp_path, monkeypatch, capsys):
    from perceptloop.cli import main

    path = tmp_path / "scene.sqlite"
    with closing(Episodes(path, create=True)) as db:
        m = ObjectMemory(db, settings("cpu"))
        m.update(0, GREEN, [TRACK], True)
    for action in ("recall", "forget", "recall"):
        monkeypatch.setattr(sys, "argv", ["perceptloop", action, "--db", str(path), "--id", "1"])
        assert main() == 0
    output = capsys.readouterr().out
    assert '"label": "cup"' in output and '"deleted": true' in output
    assert output.rstrip().endswith("[]")


def test_reject_foreign_database(tmp_path):
    path = tmp_path / "other.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE unrelated(example)")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        Episodes(path, create=True)
    assert before == path.read_bytes()


def test_reentry_diagnostic():
    script = Path(__file__).resolve().parents[1] / "scripts" / "reentry.py"
    r = json.loads(subprocess.check_output([sys.executable, str(script)]))
    assert r["correct_links"] == 3
    assert r["cases"]["ambiguous"]["event"] == "uncertain"
    assert r["cases"]["novel"]["event"] == "appeared"
    assert r["cases"]["same"]["delay_ms"] == 100


@pytest.mark.parametrize(
    "key", ["memory_capacity", "history_capacity", "reid_seconds", "retention_hours"]
)
def test_memory_settings(key):
    with pytest.raises(ValueError):
        settings("cpu", **{key: 0})
