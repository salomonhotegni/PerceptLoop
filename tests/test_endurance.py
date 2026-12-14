import json
from dataclasses import asdict

import pytest

from perceptloop.core import settings


def test_trend_excludes_startup_and_keeps_missing_samples(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from endurance_report import trend

    windows = [dict(rss=1000 if i < 6 else i, reserved=None) for i in range(60)]
    assert trend(windows, "rss") == dict(minute2=8.5, minute9=50.5, minute10=56.5, delta=48, tail=6)
    assert all(v is None for v in trend(windows, "reserved").values())
    windows[-1]["reserved"] = 60
    assert trend(windows, "reserved")["minute10"] == 60
    assert trend(windows, "reserved")["delta"] is None


def test_process_memory_tracks_complete_frames_and_requires_coverage(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from a100_report import memory_breakdown
    from process_memory import MEMORY_FIELDS, source_frame

    trace = tmp_path / "trace.jsonl"
    assert source_frame(trace) is None
    trace.write_text('{"frame": 12}\n{"frame": 13')
    assert source_frame(trace) == 12

    path = tmp_path / "memory.jsonl"
    rows = [
        {"frame": i * 300, "kib": dict.fromkeys(MEMORY_FIELDS, 1024 * (100 + i))} for i in range(60)
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows))
    report = memory_breakdown(path, 30)
    assert report["samples"] == 60
    assert report["levels_mib"]["Rss"] == [108.5, 150.5, 156.5]
    assert report["delta_mib"]["Pss_Anon"] == 48
    assert report["rss_growth_recurred"]
    path.write_text(json.dumps(rows[0]))
    with pytest.raises(ValueError, match="Incomplete"):
        memory_breakdown(path, 30)


def test_requires_all_six_trials(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from endurance_report import report

    meta = dict(
        endurance=True,
        seconds=600,
        fps=30,
        event_study=True,
        deadline_study=200,
        order=["event"] * 6,
        devices=["cpu"] * 4 + ["cuda"] * 2,
    )
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="three ten-minute"):
        report(tmp_path)


def test_validate_audits_reopened_counts_and_full_trace(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from endurance_report import validate

    cfg = asdict(
        settings(
            "local_4gb",
            device="cpu",
            policy="resource",
            appearance="adaptive",
            async_inference=True,
            robust_memory=True,
            selective_recovery=True,
            fast_retrieval=True,
            deadline_aware=True,
            event_driven=True,
            deadline_ms=200,
            long_reid_hours=3,
            reid_seconds=2,
            memory_capacity=512,
            history_capacity=8192,
            match_calibration="calibration.json",
        )
    )
    storage = dict(objects=511, events=8050, views=4000)
    audit = dict(
        counts=storage.copy(),
        integrity="ok",
        max_views=16,
        sequences=dict(objects=600, events=9500),
    )
    row = dict(
        config=cfg,
        device="cpu",
        inferred=5000,
        resources=dict(samples=600, peak_sampled_rss_mib=800),
        storage_audit=audit,
        captured=18000,
        skipped=12990,
        drained=None,
    )
    trial = dict(
        seconds=600,
        inferred=5000,
        stages=dict(delivery_ms=dict(n=5000)),
        samples=598,
        peak_rss=799,
        windows=[dict(rss=720, allocated=None, reserved=None)] * 60,
        coverage=dict(total=dict(targets=17000)),
        storage=storage,
    )
    validate(trial, row)
    assert trial["removed"] == dict(objects=89, events=1450)
    for change in (dict(seconds=599), dict(inferred=4096), dict(samples=597)):
        with pytest.raises(ValueError, match="telemetry"):
            validate(trial | change, row)
    with pytest.raises(ValueError, match="configuration"):
        validate(trial, row | dict(config=cfg | dict(defer_identity=True)))
    audit["counts"]["objects"] -= 1
    with pytest.raises(ValueError, match="storage"):
        validate(trial, row)


def test_window_gpu_counters_preserve_missing_values(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from sustained_report import summarize

    row = dict(
        resources=dict(rss_mib=55, process_cpu_pct=45),
        end_to_end_ms=3,
        memory_update_ms=None,
        detect=False,
    )
    assert summarize([row], 1, 30)["allocated"] is None
    other = row | dict(
        resources=row["resources"] | dict(allocated_mib=12, reserved_mib=30, free_mib=400)
    )
    stats = summarize([row, other], 2, 30)
    assert (
        stats["allocated"],
        stats["reserved"],
        stats["allocator_samples"],
        stats["min_free"],
    ) == (12, 30, 1, 400)
