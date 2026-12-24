from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]


@pytest.fixture
def kitti(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import kitti_eval

    return kitti_eval


def truth(kitti, *rows):
    names, truncated, occluded, boxes = zip(*rows, strict=True) if rows else [()] * 4
    return kitti.Truth(
        np.array(names, dtype=str),
        np.array(truncated, dtype=int),
        np.array(occluded, dtype=int),
        np.array(boxes, dtype=float).reshape(-1, 4),
    )


def boxes(*rows):
    return np.array(rows, dtype=float).reshape(-1, 4)


CAR = (0, 0, 100, 50)


def test_split_covers_every_sequence_once(kitti):
    assert sorted(kitti.TUNE + kitti.TEST) == [f"{i:04d}" for i in range(21)]


def test_a_label_is_found_once(kitti):
    status, required, found = kitti.assign(
        truth(kitti, ("Car", 0, 0, CAR)), boxes(CAR, CAR), "Car", "hard", 0.7
    )
    assert status.tolist() == [1, 0]
    assert required.tolist() == found.tolist() == [True]


@pytest.mark.parametrize(
    "row",
    [
        ("Van", 0, 0, CAR),
        ("Car", 1, 0, CAR),
        ("Car", 0, 3, CAR),
        ("DontCare", -1, -1, (0, 0, 300, 300)),
    ],
)
def test_optional_labels_do_not_count(kitti, row):
    status, required, _ = kitti.assign(truth(kitti, row), boxes(CAR), "Car", "hard", 0.7)
    assert status.tolist() == [-1]
    assert not required.any()


def test_other_classes_and_empty_space_are_wrong(kitti):
    row = ("Truck", 0, 0, CAR)
    assert kitti.assign(truth(kitti, row), boxes(CAR), "Car", "hard", 0.7)[0].tolist() == [0]
    assert kitti.assign(truth(kitti), boxes(CAR), "Car", "hard", 0.7)[0].tolist() == [0]


def test_required_label_wins_over_a_closer_optional_one(kitti):
    labels = truth(kitti, ("Van", 0, 0, CAR), ("Car", 0, 0, (0, 0, 100, 60)))
    status, _, found = kitti.assign(labels, boxes(CAR), "Car", "hard", 0.7)
    assert status.tolist() == [1]
    assert found.tolist() == [False, True]


def test_levels_and_small_boxes(kitti):
    small = (0, 0, 60, 30)
    labels = truth(kitti, ("Car", 0, 1, small))
    assert kitti.assign(labels, boxes(small), "Car", "easy", 0.7)[0].tolist() == [-1]
    assert kitti.assign(labels, boxes(small), "Car", "moderate", 0.7)[0].tolist() == [1]
    assert kitti.assign(truth(kitti), boxes((0, 0, 60, 24)), "Car", "hard", 0.7)[0].tolist() == [-1]


def test_average_precision(kitti):
    recalls = np.arange(1, 5) / 4
    ap = kitti.average_precision
    scores = np.array([0.9, 0.8, 0.7])
    assert ap(np.array([1, 1, 1]), scores, 3, recalls) == 1
    # Right, wrong, right for four labels: precision 1 up to recall 1/4, then 2/3 up to 1/2.
    assert ap(np.array([1, 0, 1]), scores, 4, recalls) == pytest.approx((1 + 2 / 3) / 4)
    assert ap(np.array([1, -1, 1]), scores, 4, recalls) == pytest.approx(0.5)
    assert ap(np.array([], dtype=int), np.array([]), 4, recalls) == 0
    assert np.isnan(ap(np.array([0]), np.array([0.5]), 0, recalls))


def test_average_precision_orders_by_score(kitti):
    recalls = np.array([1.0])
    assert kitti.average_precision(np.array([0, 1]), np.array([0.2, 0.9]), 1, recalls) == 1


def test_stream_filters_and_skips(kitti):
    found = [[(CAR, 0.9, "car"), (CAR, 0.3, "sports ball")], [(CAR, 0.8, "car")], []]
    text = kitti.stream(found, kitti.Config(confidence=0.4, interval=2))
    assert text.splitlines() == [
        "frame 0.0 detect",
        "det 0 0 100 50 0.9 car",
        "frame 0.1 predict",
        "frame 0.2 detect",
    ]
    assert "det 0 0 100 50 0.3 sports ball" in kitti.stream(found, kitti.Config(confidence=0.3))


def test_labels_as_detections(kitti, tmp_path):
    labels = truth(kitti, ("Van", 0, 0, CAR), ("Pedestrian", 0, 3, (1.4, 2.6, 30, 40)))
    found = kitti.label_detections([labels, truth(kitti)])
    assert found == [[((1, 3, 30, 40), 1.0, "person")], []]
    path = tmp_path / "0000.txt"
    path.write_text(kitti.stream(found, kitti.Config()))
    assert kitti.read_detections(path) == found


def test_kitti_rows(kitti):
    tracks = "\n".join(
        [
            "0 1 -5 10 60 400 0.9 1 0 0 0 3 car",
            "1 1 0 10 60 90 0.9 0 1 1 0.1 3 car",
            "2 2 0 10 60 90 0.8 0 1 0 0.1 3 person",
            "2 3 0 10 60 90 0.8 1 1 0 0 3 traffic light",
            "2 4 1300 10 1350 90 0.8 1 1 0 0 3 car",
        ]
    )

    def ids(rule):
        rows = [r.split() for r in kitti.kitti_rows(tracks, rule, 1242, 375).splitlines()]
        assert all(len(r) == 18 for r in rows)
        return [(int(r[0]), int(r[1]), r[2]) for r in rows]

    assert ids("all") == [(0, 1, "Car"), (1, 1, "Car"), (2, 2, "Pedestrian")]
    assert ids("confirmed") == [(1, 1, "Car"), (2, 2, "Pedestrian")]
    assert ids("current") == [(2, 2, "Pedestrian")]
    first = kitti.kitti_rows(tracks, "all", 1242, 375).splitlines()[0].split()
    assert first[6:10] == ["0", "10", "60", "375"]


def test_read_truth(kitti, tmp_path):
    path = tmp_path / "0000.txt"
    path.write_text("1 7 Car 0 2 -1.5 1.5 2.5 30.5 40.5 1 1 1 1 1 1 1\n")
    empty, one = kitti.read_truth(path, 2)
    assert empty.boxes.shape == (0, 4)
    assert (one.names[0], one.truncated[0], one.occluded[0]) == ("Car", 0, 2)
    assert one.boxes.tolist() == [[1.5, 2.5, 30.5, 40.5]]
    with pytest.raises(ValueError, match="past the last image"):
        kitti.read_truth(path, 1)


def test_trackeval_scores_known_answers(kitti, tmp_path):
    pytest.importorskip("trackeval")
    rows = [f"{t} {i} Car 0 0 0 {100 * i} 50 {100 * i + 80} 100" for t in range(20) for i in (1, 2)]
    labels = tmp_path / "data/training/label_02"
    labels.mkdir(parents=True)
    tail = " 1 1 1 1 1 1 1"
    (labels / "0000.txt").write_text("".join(r + tail + "\n" for r in rows))
    scorer = kitti.Scorer(tmp_path / "data", tmp_path / "work", {"0000": 20})
    swapped = [r.replace(" 1 Car", " 3 Car") if int(r.split()[0]) >= 10 else r for r in rows]
    cases = {"perfect": rows, "switch": swapped, "one": rows[::2]}
    scores = {}
    for name, lines in cases.items():
        out = tmp_path / f"work/tracks/{name}/data/0000.txt"
        out.parent.mkdir(parents=True)
        out.write_text("".join(r + tail + " 0.9\n" for r in lines))
        scores[name] = scorer.combine({"0000": scorer.sequence(name, "0000")})["car"]
    assert scores["perfect"]["HOTA"] == scores["perfect"]["MOTA"] == pytest.approx(100)
    assert (scores["switch"]["IDSW"], scores["switch"]["DetA"]) == (1, pytest.approx(100))
    assert scores["switch"]["IDF1"] == pytest.approx(75)
    assert (scores["one"]["recall"], scores["one"]["precision"]) == (50, 100)
