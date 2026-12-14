import json

import numpy as np
import pytest

from perceptloop.core import settings
from perceptloop.inference import MockDetector
from perceptloop.pipeline import run
from perceptloop.streaming import OfflineFrames


@pytest.mark.parametrize("fast", [True, False])
def test_lifecycle_sampling(monkeypatch, tmp_path, fast):
    import perceptloop.pipeline as pipeline

    clock = iter(range(10000))
    monkeypatch.setattr(pipeline, "perf_counter", lambda: next(clock))
    trace = tmp_path / "trace.jsonl"
    cfg = settings(
        "cpu",
        policy="fixed",
        interval=2,
        robust_memory=True,
        fast_retrieval=fast,
        long_reid_hours=2,
        history_capacity=3,
    )
    images = OfflineFrames((np.zeros((48, 64, 3), np.uint8) for _ in range(10)), 30)
    r = run(
        images,
        cfg,
        MockDetector(),
        offline=True,
        headless=True,
        trace=trace,
        db=tmp_path / "test.sqlite",
    )
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert len(rows) == 10
    assert r["lifecycle"] == rows[-1]["lifecycle"]
    assert r["lifecycle"]["objects"] == 1 and r["lifecycle"]["events"] == 3
    assert r["lifecycle"]["views"] > 0
    assert r["lifecycle"]["database_bytes"] > 0
    for row in rows:
        assert row["resources"]["process_cpu_pct"] >= 0
        assert ("retrieval_cache" in row) == fast
        assert (row["memory_update_ms"] is not None) == row["detect"]
        assert row["lifecycle"]["events"] <= 3


def test_churn_across_restarts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from lifecycle import compare

    result = compare(tmp_path)
    assert result["identical_events"] == 543
    assert result["returns"] == 29
    before, forgot, relearned, expired = result["snapshots"][-4:]
    assert [s["storage"]["objects"] for s in (before, forgot, relearned, expired)] == [
        32,
        31,
        32,
        0,
    ]
    assert forgot["storage"]["views"] == before["storage"]["views"] - 3
    assert expired["cache"]["objects"] == 0


def test_trace_audit_includes_drain_and_drops(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from sustained_report import audit

    state = dict(objects=1, events=1, views=2)
    cfg = dict(memory_capacity=1, history_capacity=2, fast_retrieval=False)
    report = dict(
        mode="paced",
        device="cpu",
        initial_device="cpu",
        captured=11,
        pending=0,
        rendered=0,
        processed=2,
        dropped=9,
        inferred=1,
        skipped=1,
        accepted=1,
        stale=0,
        config=cfg,
        persistent=True,
        lifecycle=state,
        detector_passes=1,
        gpu={},
        memory_events={},
        drained=dict(frame=10, delivery_ms=85, stale=False),
    )
    (tmp_path / "0-scalar.json").write_text(json.dumps(report))
    rows = [
        dict(
            frame=i,
            end_to_end_ms=5,
            memory_update_ms=None,
            resources=None,
            completion=None,
            detect=i == 10,
        )
        for i in [3, 10]
    ]
    path = tmp_path / "0-scalar.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    meta = dict(seconds=11, fps=1, device="cpu")
    trial = audit(tmp_path, "0-scalar", meta)
    assert trial["delivery95"] == 85 and trial["memory95"] is None
    assert [w["dropped"] for w in trial["windows"]] == [9, 0]
    rows[0]["memory_update_ms"] = 1
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="association timing"):
        audit(tmp_path, "0-scalar", meta)
    rows[0]["memory_update_ms"] = None
    path.write_text("\n".join(map(json.dumps, reversed(rows))))
    with pytest.raises(ValueError, match="order"):
        audit(tmp_path, "0-scalar", meta)


@pytest.mark.parametrize("field,value", [("objects", 3), ("events", 5), ("views", 33)])
def test_memory_bounds(monkeypatch, field, value):
    monkeypatch.syspath_prepend("scripts")
    from sustained import check_bounds

    cfg = dict(memory_capacity=2, history_capacity=4)
    state = dict(objects=2, events=4, views=32)
    with pytest.raises(RuntimeError, match="bound"):
        check_bounds(state | {field: value}, cfg, None)
    with pytest.raises(RuntimeError, match="bound"):
        check_bounds(state, cfg, dict(objects=2, array_bytes=8497))
