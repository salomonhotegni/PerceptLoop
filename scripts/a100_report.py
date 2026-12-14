"""Audit the DS4E focused experiments and evaluate their predeclared gates."""

import argparse
import json
from pathlib import Path
from statistics import median

from deadline_report import analyze
from endurance_report import validate
from process_memory import MEMORY_FIELDS
from study import write
from sustained import A100_STUDIES

MIB_KIB = 1024
RSS_REPEAT_MIB = 8


def memory_breakdown(path, fps):
    with path.open() as stream:
        samples = [json.loads(line) for line in stream]
    samples = [sample for sample in samples if sample["frame"] is not None]
    if len(samples) < 54 or any(not set(MEMORY_FIELDS) <= s["kib"].keys() for s in samples):
        raise ValueError("Incomplete process memory telemetry")

    def level(start, field):
        values = [
            sample["kib"][field] / MIB_KIB
            for sample in samples
            if start <= sample["frame"] / fps < start + 60
        ]
        if len(values) < 5:
            raise ValueError(f"Insufficient process memory samples in minute {start // 60 + 1}")
        return median(values)

    levels = {key: [level(start, key) for start in (60, 480, 540)] for key in MEMORY_FIELDS}
    deltas = {key: round(values[-1] - values[0], 3) for key, values in levels.items()}
    return dict(
        samples=len(samples),
        minutes=[2, 9, 10],
        levels_mib=levels,
        delta_mib=deltas,
        rss_growth_recurred=deltas["Rss"] >= RSS_REPEAT_MIB,
    )


def compare(trials):
    control, candidate = [trials[i] for i in (0, 3)], [trials[i] for i in (1, 2)]

    def scores(group):
        total = [trial["coverage"]["total"] for trial in group]
        return dict(
            coverage=sum(row["covered"] for row in total) / sum(row["targets"] for row in total),
            stale=sum(t["stale"] for t in group) / sum(t["inferred"] for t in group),
            drops=sum(t["dropped"] for t in group) / sum(t["captured"] for t in group),
            delivery95=median(t["delivery95"] for t in group),
            delivery99=max(t["stages"]["delivery_ms"]["p99"] for t in group),
            age99=max(t["age99"] for t in group),
            peak_allocated=max(t["gpu"]["peak_allocated_mib"] for t in group),
        )

    a, b = scores(control), scores(candidate)
    checks = dict(
        coverage=b["coverage"] >= a["coverage"] - 0.01,
        stale=b["stale"] <= a["stale"] + 0.005,
        drops=b["drops"] <= a["drops"] + 0.005,
        delivery=b["delivery99"] <= min(200, a["delivery99"] + 3),
        frame_age=b["age99"] <= a["age99"] + 3,
        benefit=b["delivery95"] <= 0.9 * a["delivery95"]
        or b["peak_allocated"] <= 0.9 * a["peak_allocated"],
    )
    return dict(control=a, candidate=b, checks=checks, advance=all(checks.values()))


def report(root, reference):
    meta = json.loads((root / "manifest.json").read_text())
    study = meta["a100_study"]
    seconds, variants = A100_STUDIES[study]
    original = json.loads(reference.read_text())
    if (
        meta["seconds"] != seconds
        or meta["fps"] != 30
        or meta["variants"] != [list(variant) for variant in variants]
        or meta["devices"] != ["cuda"] * len(variants)
        or meta["inputs"] != original["inputs"]
        or meta["files"].get("runs/confidence14/calibration.json")
        != original["files"]["runs/confidence14/calibration.json"]
        or (study == "memory" and meta["video"] != original["video"])
    ):
        raise ValueError("A100 study inputs or trial order differ from the protocol")
    targets = json.loads((root / "targets.json").read_text())
    if len(targets["truth"]) != seconds * 30:
        raise ValueError("Incomplete target timeline")
    trials = []
    baseline = None
    for i, (precision, buffer) in enumerate(variants):
        name = f"{i}-cuda-event"
        row = json.loads((root / (name + ".json")).read_text())
        baseline = baseline or row["config"]
        config = baseline | dict(precision=precision, buffer=buffer)
        trial = analyze(root, name, meta | dict(device="cuda", config=config), targets)
        validate(trial, row, seconds=seconds, precision=precision)
        if row["precision"] != precision or row["warmup"] != 5:
            raise ValueError("Unexpected realized precision or warmup")
        trial.update(precision=precision, buffer=buffer)
        if study == "memory":
            trial["process_memory"] = memory_breakdown(root / f"{name}-memory.jsonl", 30)
        trials.append(trial)
    comparison = None if study == "memory" else compare(trials)
    return dict(manifest=meta, trials=trials, comparison=comparison)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("runs/ds4e-endurance/manifest.json"))
    args = parser.parse_args()
    data = report(args.root, args.reference)
    write(args.root / "summary.json", data)
    for trial in data["trials"]:
        print(
            trial["name"],
            trial["precision"],
            trial["buffer"],
            trial["dropped"],
            trial["stale"],
            trial["delivery95"],
            trial["stages"]["delivery_ms"]["p99"],
            trial["coverage"]["total"],
        )
        if "process_memory" in trial:
            print(trial["process_memory"])
    if data["comparison"] is not None:
        print(data["comparison"])


if __name__ == "__main__":
    main()
