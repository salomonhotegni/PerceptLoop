import json
from pathlib import Path

import numpy as np
import pytest

from perceptloop.core import settings
from perceptloop.crop_ranker import FEATURES, SCHEMA, CropRanker, candidates, features
from perceptloop.inference import MockDetector
from perceptloop.pipeline import run
from perceptloop.recovery import RecoveryPlanner
from perceptloop.scheduling import Load
from perceptloop.streaming import OfflineFrames

SHAPE = (100, 200)
IMAGE = np.zeros((*SHAPE, 3), np.uint8)
THUMB = np.zeros((54, 96), np.uint8)
CENTER = (50, 0, 150, 100)
LEFT = (0, 0, 100, 100)
RIGHT = (100, 0, 200, 100)


def save(tmp_path, weights):
    path = tmp_path / "crop.json"
    path.write_text(json.dumps(dict(schema=SCHEMA, features=FEATURES, weights=weights)))
    return str(path)


def test_candidates_and_tie_order():
    assert candidates(SHAPE, CENTER) == [CENTER, LEFT, RIGHT]
    assert candidates((200, 100), (0, 10, 100, 110)) == [
        (0, 10, 100, 110),
        (0, 50, 100, 150),
        (0, 0, 100, 100),
        (0, 100, 100, 200),
    ]
    assert CropRanker((0.0,) * 7).select(SHAPE, THUMB, None, LEFT) == LEFT
    assert CropRanker((1.0,) + (0.0,) * 6).select(SHAPE, THUMB, None, LEFT) == CENTER


def test_local_features_follow_content():
    cur = THUMB.copy()
    cur[:, 80:] = 255
    boxes = candidates(SHAPE, CENTER)
    x = features(SHAPE, cur, THUMB, boxes)
    assert x.shape == (3, len(FEATURES)) and np.isfinite(x).all()
    assert x[2, 1] > 0 and x[1, 1] == 0
    assert not features(SHAPE, cur, None, boxes)[:, 1:3].any()
    assert CropRanker((0.0, 1.0) + (0.0,) * 5).select(SHAPE, cur, THUMB, CENTER) == RIGHT


@pytest.mark.parametrize(
    "weights", [[1], [False] * 7, [float("nan")] * 7, [float("inf")] * 7, [101] * 7, ["1"] * 7]
)
def test_bad_parameters(tmp_path, weights):
    with pytest.raises(ValueError):
        CropRanker.load(save(tmp_path, weights))


def test_wrong_schema_and_size(tmp_path):
    path = Path(save(tmp_path, [0] * 7))
    data = json.loads(path.read_text())
    data["features"].reverse()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        CropRanker.load(str(path))
    path.write_bytes(b" " * 4097)
    with pytest.raises(ValueError, match="Oversized"):
        CropRanker.load(str(path))


def test_requires_planner_and_preserves_credit(tmp_path):
    path = save(tmp_path, [-1] + [0] * 6)
    with pytest.raises(ValueError):
        settings("cpu", crop_model=path)
    for value in (" ", True):
        with pytest.raises(ValueError):
            settings("cpu", selective_recovery=True, crop_model=value)
    planner = RecoveryPlanner(settings("cpu", selective_recovery=True, crop_model=path))
    assert planner.choose(IMAGE, 0, None, None, Load(), 0) == (LEFT, "initial_probe")
    assert planner.proposal == CENTER and planner.credit == 4
    assert planner.choose(IMAGE, 0.1, None, None, Load(gpu_pct=99), 0) == (None, "pressure")
    assert planner.proposal is None and planner.credit == 4


def test_pipeline_accounting(tmp_path):
    path = save(tmp_path, [-1] + [0] * 6)
    cfg = settings("cpu", selective_recovery=True, crop_model=path)
    trace = tmp_path / "events.jsonl"
    row = run(
        OfflineFrames(iter([IMAGE]), 24),
        cfg,
        MockDetector(),
        offline=True,
        headless=True,
        trace=trace,
    )
    record = json.loads(trace.read_text())
    assert record["recovery_box"] == list(LEFT)
    assert record["recovery_proposal"] == list(CENTER)
    assert row["rerouted_crops"] == row["recovery_calls"] == 1
    assert row["detector_passes"] == 2


def test_matching_and_periodic_control(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from crop_study import compare, periodic

    for n in range(32):
        for k in range(n + 1):
            positions = periodic(n, k)
            assert len(positions) == k and positions <= set(range(n))
    a = [[dict(name="clip", frame=i, box=LEFT if i == 0 else None) for i in range(4)]]
    b = [[dict(name="clip", frame=i, box=CENTER if i == 2 else None) for i in range(4)]]
    compare(a, b, "periodic")
    with pytest.raises(ValueError):
        compare(a, b, "ranked")
    b[0][0]["box"] = RIGHT
    with pytest.raises(ValueError):
        compare(a, b, "periodic")
    compare(a, b, "rollout")


def test_ridge_uses_relative_targets(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from train_crops import fit

    x = np.array([features(SHAPE, THUMB, None, [LEFT, CENTER, RIGHT])])
    y = np.array([[0, 1, 0]])
    weights = fit(x, y)
    assert weights[0] > 0
    np.testing.assert_allclose(weights, fit(x + 1, y + 7), atol=1e-10)
    with pytest.raises(ValueError):
        fit(x, y * 0)
