import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from perceptloop.calibration import VERSION, Calibration, bucket
from perceptloop.core import Detection, settings
from perceptloop.episodes import Episodes
from perceptloop.memory import ObjectMemory
from perceptloop.tracking import Track


def model(tmp_path, counts=None):
    path = tmp_path / "model.json"
    path.write_text(
        json.dumps(
            dict(
                version=VERSION,
                counts=counts if counts is not None else [[1, 6], [2, 5], [4, 2], [7, 0]],
            )
        )
    )
    return str(path)


def test_monotonic_and_missing_support(tmp_path):
    path = model(tmp_path, [[3, 0], [0, 3], [0, 0], [2, 0]])
    cal = Calibration.load(Path(path))
    assert cal.estimate(0) == cal.estimate(0.80) == 0.5
    assert cal.estimate(0.90) is None and cal.estimate(1) is None
    assert bucket(0.96) == 3
    with pytest.raises(ValueError):
        bucket(float("nan"))


@pytest.mark.parametrize(
    "bad", [[], [[0, 1]] * 4, [[False, 2]] * 4, [[1, -1]] * 4, [[1, 2, 3]] * 4]
)
def test_bad_counts(tmp_path, bad):
    with pytest.raises(ValueError):
        Calibration.load(Path(model(tmp_path, bad)))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(gallery_size=1),
        dict(appearance="hybrid"),
        dict(min_match_confidence=True),
        dict(min_match_confidence=0),
        dict(min_match_confidence=float("nan")),
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        settings("cpu", match_calibration="counts.json", **kwargs)


def observe(memory, tid, white_rows=0, label="car"):
    box = (0, 0, 32, 32)
    image = np.zeros((32, 32, 3), np.uint8)
    image[:white_rows] = 255
    d = Detection(box, label, 0.91, np.eye(1, 672, dtype="<f4").tobytes())
    s = Track(tid, label, box, 0.91, True, True, 0, 0, 0, box)
    memory.update(tid, image, [s], True, detections=[d])


@pytest.mark.parametrize(
    "mode,rows,expected",
    [("adaptive", 9, "low_confidence"), ("color", 4, "low_confidence"), ("color", 0, "accepted")],
)
def test_decision_persistence(tmp_path, mode, rows, expected):
    cfg = settings("cpu", appearance=mode, match_calibration=model(tmp_path))
    path = tmp_path / "events.sqlite"
    with closing(Episodes(path, create=True)) as db:
        m = ObjectMemory(db, cfg)
        observe(m, 1)
        observe(m, 2, rows)
        assert m.events["match_" + expected] == 1
        assert m.last_events[-1]["match_decision"] == expected
        if mode == "adaptive":
            assert m.events["deep_verified"] == 1
        oid = m.links[2]
        assert (oid == 1) == (expected == "accepted")
        if expected != "accepted":
            assert db.db.execute("SELECT hits FROM objects WHERE id=1").fetchone()[0] == 1
            assert (
                db.db.execute("SELECT descriptor FROM objects WHERE id=?", (oid,)).fetchone()[0]
                is None
            )
    with closing(Episodes(path)) as db:
        event = db.recent(1, history=True)[0]
        assert event["match_decision"] == expected and event["match_cutoff"] == 0.8
        assert event["confidence"] == 0.91 and event["match_confidence"] != event["similarity"]
        db.forget(oid)
        assert db.db.execute("SELECT count(*) FROM match_decisions").fetchone()[0] == 0


def test_insufficient_evidence_and_retention(tmp_path):
    cfg = settings(
        "cpu",
        match_calibration=model(tmp_path, [[0, 4], [1, 2], [2, 2], [1, 0]]),
        history_capacity=1,
    )
    with closing(Episodes(None, create=True)) as db:
        m = ObjectMemory(db, cfg)
        observe(m, 1)
        observe(m, 2)
        assert m.events["match_unsupported"] == 1 and m.links[2] != 1
        assert m.last_events[-1]["match_confidence"] is None
        observe(m, 3, label="person")
        assert not m.links
        assert db.db.execute("SELECT count(*) FROM match_decisions").fetchone()[0] == 0


def test_invalid_schema_before_creation(tmp_path):
    with closing(Episodes(None, create=True)) as db:
        db.db.execute("CREATE TABLE match_decisions(bad)")
        with pytest.raises(ValueError, match="schema"):
            ObjectMemory(
                db, settings("cpu", appearance="adaptive", match_calibration=model(tmp_path))
            )
        assert not db.db.execute("SELECT 1 FROM sqlite_master WHERE name='deep_anchors'").fetchone()


def test_split_lock_and_pair_weighting(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from confidence_study import counts

    rows = [dict(reference="a", query="a", scores=[1, 0.98, 0.93])]
    assert counts(rows, [("a",)]) == [[0, 0], [0, 0], [1, 0], [1, 0]]
    with pytest.raises(ValueError):
        counts(rows, [("b",)])
