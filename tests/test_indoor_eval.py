from pathlib import Path

import pytest


@pytest.fixture
def indoor(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import indoor_eval

    return indoor_eval


def track(uid, box, label="cup", object_id=None, confirmed=True, misses=0):
    return dict(
        id=uid, box=box, label=label, object_id=object_id, confirmed=confirmed, misses=misses
    )


def test_counts_found_objects_and_identities(indoor):
    frames = [0, 30, 60]
    glass = dict(id=5, label="Glass", bounding_boxes=[[0, 0, 0.5, 0.5]] * 3, frame_ids=frames)
    spray = dict(id=6, label="spray", bounding_boxes=[[0, 0, 1, 1]] * 3, frame_ids=frames)
    video = dict(
        metadata=dict(resolution=[100, 200], frame_rate=30), object_tracking=[glass, spray]
    )
    box = [0, 0, 100, 50]
    rows = {
        0: dict(tracks=[track(1, box, object_id=9), track(2, [150, 50, 200, 100])]),
        30: dict(tracks=[track(3, box, "wine glass", object_id=9), track(4, box, "dog")]),
        60: dict(tracks=[track(5, box, misses=1), track(6, box, confirmed=False)]),
    }
    c = indoor.count(video, rows, 4)
    assert (c["labels"], c["found"], c["tracks"]) == (3, 2, 3)
    r = indoor.summary([c, c])
    assert r["found_pct"] == pytest.approx(200 / 3) and r["matching_pct"] == pytest.approx(200 / 3)
    assert r["track_ids_per_object"] == 2 and r["memory_ids_per_object"] == 1
    assert r["same_memory_id_pct"] == 100
    assert r["lines_per_minute"] == pytest.approx(4 / (3 / 30 / 60))


def test_no_labels_or_tracks(indoor):
    video = dict(metadata=dict(resolution=[100, 200], frame_rate=30), object_tracking=[])
    assert indoor.summary([indoor.count(video, {0: dict(tracks=[])}, 0)])["found_pct"] == 0
