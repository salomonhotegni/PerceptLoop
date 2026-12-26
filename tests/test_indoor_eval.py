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
    c = indoor.count(
        video, rows, ["    0.0 s  cup #9 appeared", "    1.0 s  cup #9 is no longer seen"] * 2
    )
    assert (c["labels"], c["found"], c["tracks"]) == (3, 2, 3)
    r = indoor.summary([c, c])
    assert r["found_pct"] == pytest.approx(200 / 3) and r["matching_pct"] == pytest.approx(200 / 3)
    assert r["track_ids_per_object"] == 2 and r["memory_ids_per_object"] == 1
    assert r["same_memory_id_pct"] == 100
    assert r["lines_per_minute"] == pytest.approx(4 / (3 / 30 / 60))


def test_no_labels_or_tracks(indoor):
    video = dict(metadata=dict(resolution=[100, 200], frame_rate=30), object_tracking=[])
    assert indoor.summary([indoor.count(video, {0: dict(tracks=[])}, [])])["found_pct"] == 0


def test_counts_joined_and_announced_objects(indoor):
    frames, left, right = [0, 30, 60], [0, 0, 0.5, 1], [0.5, 0, 1, 1]
    cups = [
        dict(id=i, label="mug", bounding_boxes=[b] * 3, frame_ids=frames)
        for i, b in enumerate((left, right))
    ]
    video = dict(metadata=dict(resolution=[100, 100], frame_rate=30), object_tracking=cups)
    a, b = [0, 0, 50, 100], [50, 0, 100, 100]
    rows = {
        f: dict(tracks=[track(1, a, object_id=1), track(2, b, object_id=1 if f else 2)])
        for f in frames
    }
    r = indoor.summary([indoor.count(video, rows, ["    0.0 s  cup #2 appeared"])])
    assert r["joined_ids_pct"] == 50 and r["announced_pct"] == 50


def test_fetch_can_leave_out_videos_already_used(indoor, tmp_path, monkeypatch):
    import argparse
    import json
    import zipfile

    items = [dict(id=i, label="cup", frame_ids=[0] * 5) for i in range(3)]
    data = {
        k: dict(metadata=dict(is_camera_moving=False), object_tracking=items) for k in ("a", "b")
    }
    for name in ("old", "new"):
        (tmp_path / name).mkdir()
    (tmp_path / "old" / "chosen.json").write_text('{"a": {}}')
    with zipfile.ZipFile(tmp_path / "new" / "valid_annotations.zip", "w") as z:
        z.writestr("all_valid.json", json.dumps(data))
    monkeypatch.setattr(indoor, "Remote", lambda url: 1 / 0)
    args = argparse.Namespace(
        data=tmp_path / "new", exclude=tmp_path / "old", count=1, moving_camera=False
    )
    with pytest.raises(ZeroDivisionError):
        indoor.fetch(args)
    assert list(json.loads((tmp_path / "new" / "chosen.json").read_text())) == ["b"]
