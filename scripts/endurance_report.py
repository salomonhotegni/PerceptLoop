"""Audit the six isolated production runs. Build a self-contained local report."""

import argparse
import json
from pathlib import Path
from statistics import median

from deadline_report import analyze


def trend(windows, metric):
    """Compare minute two and the final two minutes, excluding startup."""

    def level(part):
        valid = [w[metric] for w in part if w[metric] is not None]
        return median(valid) if valid else None

    first, previous, last = (level(part) for part in (windows[6:12], windows[-12:-6], windows[-6:]))
    return dict(
        minute2=first,
        minute9=previous,
        minute10=last,
        delta=round(last - first, 3) if None not in (first, last) else None,
        tail=round(last - previous, 3) if None not in (previous, last) else None,
    )


def validate(trial, row, *, seconds=600, precision="fp32"):
    cfg = row["config"]
    expected = dict(
        policy="resource",
        appearance="adaptive",
        async_inference=True,
        robust_memory=True,
        selective_recovery=True,
        fast_retrieval=True,
        deadline_aware=True,
        event_driven=True,
        defer_identity=False,
        memory_capacity=512,
        history_capacity=8192,
        deadline_ms=200,
        long_reid_hours=3,
        reid_seconds=2,
        precision=precision,
    )
    if any(cfg.get(k) != v for k, v in expected.items()) or not cfg["match_calibration"]:
        raise ValueError("Unexpected endurance configuration")
    if not (
        trial["seconds"] >= seconds - 1 / 30
        and trial["inferred"] == row["inferred"] == trial["stages"]["delivery_ms"]["n"]
        and trial["samples"] + 2 == row["resources"]["samples"]
        and trial["samples"] > 0
        and trial["peak_rss"] <= row["resources"]["peak_sampled_rss_mib"]
        and len(trial["windows"]) == seconds // 10
        and trial["coverage"]["total"]["targets"] > 0
    ):
        raise ValueError("Incomplete endurance telemetry")
    audit = row["storage_audit"]
    counts = {key: trial["storage"][key] for key in ("objects", "events", "views")}
    if audit["counts"] != counts or audit["integrity"] != "ok" or not 0 <= audit["max_views"] <= 16:
        raise ValueError("Invalid storage audit")
    removed = {key: audit["sequences"][key] - counts[key] for key in ("objects", "events")}
    if min(removed.values()) < 0:
        raise ValueError("Invalid SQLite sequence")
    trial.update(
        device=row["device"],
        captured=row["captured"],
        skipped=row["skipped"],
        drained=int(bool(row["drained"])),
        storage_audit=audit,
        removed=removed,
        resources=row["resources"],
        trends={key: trend(trial["windows"], key) for key in ("rss", "allocated", "reserved")}
        if seconds == 600
        else {},
    )


def report(root):
    meta = json.loads((root / "manifest.json").read_text())
    devices = meta["devices"]
    if not (
        meta["endurance"]
        and meta["seconds"] == 600
        and meta["fps"] == 30
        and meta["event_study"]
        and meta["deadline_study"] == 200
        and meta["order"] == ["event"] * 6
        and sorted(devices) == ["cpu"] * 3 + ["cuda"] * 3
    ):
        raise ValueError("Expected three ten-minute event runs on each device")
    targets = json.loads((root / "targets.json").read_text())
    if len(targets["truth"]) != 18000:
        raise ValueError("Incomplete target timeline")
    trials = []
    config = None
    for i, device in enumerate(devices):
        name = f"{i}-{device}-event"
        row = json.loads((root / (name + ".json")).read_text())
        config = (config or row["config"]) | dict(device=device)
        trial = analyze(root, name, meta | dict(device=device, config=config), targets)
        validate(trial, row)
        trials.append(trial)
    return dict(trials=trials, manifest=meta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    data = report(root)
    encoded = json.dumps(data, allow_nan=False, indent=2)
    page = Path(__file__).with_name("endurance.html").read_text(encoding="utf-8")
    (root / "summary.json").write_text(encoded, encoding="utf-8")
    (root / "report.html").write_text(
        page.replace("@DATA", encoded.replace("<", r"\u003c")), encoding="utf-8"
    )
    for t in data["trials"]:
        print(
            t["name"], t["processed"], t["dropped"], t["stale"], t["age95"], t["age99"], t["trends"]
        )


if __name__ == "__main__":
    main()
