import json
from pathlib import Path

import pytest

from perceptloop.value import FEATURES, SPLINE_FEATURES, ValueModel, spline, vector


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_spline_knot_and_schema(tmp_path):
    p = tmp_path / "model.json"
    d = dict(
        schema=2,
        features=SPLINE_FEATURES,
        threshold=0.1,
        weights=[0] * len(FEATURES) + [1, 0, 0, 0, 0, 0],
    )
    p.write_text(json.dumps(d))
    model = ValueModel.load(str(p))
    for motion, expected in [(0, 0), (0.02, 0), (0.42, 0.4)]:
        x = vector(motion, 0, 100, 0, False)
        assert len(spline(x)) == len(SPLINE_FEATURES)
        assert model.predict(x) == pytest.approx(expected)
    p.write_text(json.dumps(d | dict(schema=1)))
    with pytest.raises(ValueError):
        ValueModel.load(str(p))


def test_refit_variants_exclude_interactions(scripts, tmp_path):
    from train_value import REMOVE, sha, train

    rows = [
        dict(
            sequence=name,
            hz=6,
            features=dict(
                gap_ms=i * 25,
                motion=i / 10,
                local_fraction=i / 10,
                uncertainty=i / 10,
                memory_signal="risk" if i > 3 else None,
            ),
            targets=dict(gain=i / 12),
        )
        for name in ("a", "b")
        for i in range(1, 9)
    ]
    f = tmp_path / "training.jsonl"
    f.write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(training=sha(f), spec=dict(train=["a", "b"], val=["c"], budgets=[6])))
    )
    for variant, removed in REMOVE.items():
        train(tmp_path, variant)
        model = ValueModel.load(
            str(tmp_path / ("model.json" if variant == "linear" else variant + ".json"))
        )
        assert all(model.weights[FEATURES.index(k)] == 0 for k in removed)
        if variant == "timer":
            assert model.predict(vector(0, 0, 100, 0, False)) == model.predict(
                vector(1, 1, 100, 1, True)
            )
            assert model.weights[3] != 0


def test_uniform_controls_follow_each_model(scripts):
    from robust import compare

    rows = {
        n: dict(
            selected=dict(HOTA=0.5, calls=2, matched="uniform"),
            timer=dict(HOTA=0.4, calls=3, matched="uniform_3"),
            uniform=dict(calls=2, HOTA=0.35),
            uniform_3=dict(calls=3, HOTA=0.6),
        )
        for n in ("a", "b")
    }
    spec = dict(seed=42, bootstrap=100)
    diffs = compare(rows, ["timer", "selected"], spec)
    assert diffs["timer"]["vs_uniform"]["delta"] == pytest.approx(-0.2)
    assert diffs["selected"]["vs_timer"]["delta"] == pytest.approx(0.1)
    rows["a"]["uniform_3"]["calls"] = 2
    with pytest.raises(ValueError, match="Unmatched"):
        compare(rows, ["timer"], spec)


def test_paced_aggregation_separates_drops_and_skips(scripts):
    from pressure import summarize

    r = dict(captured=10, processed=8, dropped=2, inferred=3, skipped=5, end_to_end_ms=dict(p95=40))
    result = summarize([dict(policy="timer", fps=60, result=r)] * 2)
    assert result == [
        dict(
            policy="timer",
            fps=60,
            repeats=2,
            p95=40,
            captured=20,
            processed=16,
            dropped=4,
            inferred=6,
            skipped=10,
        )
    ]
