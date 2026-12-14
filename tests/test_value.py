import json
from pathlib import Path

import numpy as np
import pytest

from perceptloop.core import settings
from perceptloop.inference import MockDetector
from perceptloop.pipeline import run
from perceptloop.scheduling import Load, Scheduler
from perceptloop.streaming import OfflineFrames
from perceptloop.value import FEATURES, ValueModel

IMAGE = np.zeros((54, 96, 3), np.uint8)


def config(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(
        json.dumps(
            dict(schema=1, features=FEATURES, weights=[0, 1, 0, 0, 0, 0, 0, 0], threshold=0.5)
        )
    )
    return settings("cpu", policy="learned", value_model=str(path), budget_hz=10)


def test_gain_controls_wait_and_saved_time(tmp_path):
    s = Scheduler(config(tmp_path))
    assert s.decide(0, 0, IMAGE).reason == "initial"
    low = s.decide(1, 0.1, IMAGE)
    assert not low.detect and low.predicted_gain == 0
    assert s.decide(2, 0.15, IMAGE).reason == "value_timeout"
    high = s.decide(3, 0.2, 255 - IMAGE)
    assert high.detect and high.predicted_gain == 1 and high.reason == "value"
    assert s.decide(4, 0.25, IMAGE).reason == "defer_budget"


def test_pressure_compute_and_refresh(tmp_path):
    s = Scheduler(config(tmp_path))
    s.decide(0, 0, IMAGE)
    s.decide(1, 0.15, IMAGE)
    s.observe(90)
    assert s.decide(2, 0.25, 255 - IMAGE).reason == "defer_budget"
    low = Load(free_mib=1)
    assert s.decide(3, 0.45, 255 - IMAGE, load=low).reason == "defer_vram"
    assert s.decide(4, 0.65, IMAGE, load=low).reason == "refresh"


def test_pipeline_records_pre_action_value(tmp_path):
    trace = tmp_path / "frames.jsonl"
    result = run(
        OfflineFrames(iter([IMAGE, 255 - IMAGE, IMAGE]), 10),
        config(tmp_path),
        MockDetector(),
        offline=True,
        headless=True,
        trace=trace,
    )
    assert result["inferred"] == 3
    assert [json.loads(line)["predicted_gain"] for line in trace.read_text().splitlines()] == [
        None,
        1,
        1,
    ]


def test_validate_model(tmp_path):
    with pytest.raises(ValueError):
        settings("cpu", policy="learned")
    with pytest.raises(ValueError):
        settings("cpu", value_model="model.json")
    path = Path(config(tmp_path).value_model)
    data = json.loads(path.read_text())
    for bad in (dict(features=[]), dict(weights=[0]), dict(threshold=float("nan")), dict(schema=2)):
        path.write_text(json.dumps(data | bad))
        with pytest.raises(ValueError):
            ValueModel.load(str(path))


def test_training_rejects_validation_and_uses_only_inputs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_value import sha, train

    rows = [
        dict(
            sequence=name,
            hz=3,
            features=dict(
                gap_ms=100, motion=i, local_fraction=i, uncertainty=0, memory_signal=None
            ),
            targets=dict(gain=i * 0.2),
        )
        for name in ("a", "b")
        for i in range(2)
    ]

    def prepare():
        path = tmp_path / "training.jsonl"
        path.write_text("\n".join(map(json.dumps, rows)))
        spec = dict(train=["a", "b"], val=["c"], budgets=[3])
        (tmp_path / "manifest.json").write_text(json.dumps(dict(spec=spec, training=sha(path))))

    prepare()
    train(tmp_path)
    assert ValueModel.load(str(tmp_path / "model.json")).weights[1] > 0
    rows[0]["sequence"] = "c"
    prepare()
    with pytest.raises(ValueError, match="Unexpected"):
        train(tmp_path)


def test_policy_summary_accepts_clip_specific_uniform_controls(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from evaluate_value import budget_summary

    scores = dict(
        HOTA=0.5,
        IDF1=0.5,
        call_fraction=0.5,
        p95_ms=10,
        cost_ms_per_s=10,
        rss_mib=100,
        vram_mib=10,
        calls=4,
        frames=8,
        IDSW=0,
    )
    named = dict.fromkeys(("selected", "timer", "fixed", "resource", "uniform"), scores)
    panel = {"a": named, "b": named | {"uniform_6": scores | {"calls": 6}}}
    summary = budget_summary(panel, dict(seed=63, bootstrap=10, fps=24), 6, True)
    assert summary["val"].keys() == named.keys()
    assert summary["gate"]["uniform_calls_match"]
    assert not summary["gate"]["timer_hota_gain"]
