"""Join the paired paced replay to the frozen same-class restart controls."""

import argparse
import json
from collections import Counter
from pathlib import Path

from deadline_report import analyze
from sustained_report import percentile


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def contrast(before, after):
    changes = []
    shared = Counter()
    for a, b in zip(before["trials"], after["trials"], strict=True):
        if any(a[k] != b[k] for k in ("reference", "query", "positive")):
            raise ValueError("Mismatched restart pair")
        if a["covered"] and b["covered"]:
            shared["positive" if a["positive"] else "negative"] += 1
        if (a["covered"], a["linked"]) != (b["covered"], b["linked"]):
            changes.append(
                dict(
                    reference=a["reference"],
                    query=a["query"],
                    positive=a["positive"],
                    before=a["reason"],
                    after=b["reason"],
                )
            )
    keys = ("positive_coverage", "negative_coverage", "correct", "false_merges")
    return dict(
        control={k: before[k] for k in keys},
        deferred={k: after[k] for k in keys},
        shared=dict(shared),
        changes=changes,
    )


def audit_waits(root, name):
    report = read(root / (name + ".json"))
    counts = report["memory_events"]
    reasons = Counter()
    times = []
    wait_count = 0
    with (root / (name + ".jsonl")).open() as stream:
        for line in stream:
            row = json.loads(line)
            for w in row.get("identity_waits", []):
                if (
                    not 1 <= w["attempt"] <= 3
                    or not row["completion"]
                    or row["completion"]["stale"]
                ):
                    raise ValueError("Invalid pending identity")
                if w["source_s"] != row["completion"]["source_s"]:
                    raise ValueError("Wrong deferred timestamp")
                wait_count += 1
                reasons[w["reason"]] += 1
            for event in row["memory_events"]:
                if "identity_delay_ms" in event:
                    if (
                        not 1 <= event["deferred_measurements"] <= 3
                        or event["identity_delay_ms"] < 0
                    ):
                        raise ValueError("Invalid identity delay")
                    times.append(event["identity_delay_ms"])
    # The final drain can update memory without an output trace row.
    total = counts.get("identity_deferred", 0)
    reused = counts.get("identity_reused", 0)
    new = counts.get("identity_new", 0)
    if (
        wait_count > total
        or len(times) > reused + new
        or (not report["drained"] and (wait_count != total or len(times) != reused + new))
    ):
        raise ValueError("Inconsistent pending identity accounting")
    return dict(
        measurements=total,
        reasons=dict(reasons),
        reused=reused,
        new=new,
        abandoned=counts.get("identity_abandoned", 0),
        pending=report.get("pending_identities", 0),
        resolved_samples=len(times),
        median_ms=percentile(times, 50),
        p95_ms=percentile(times),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--controls", required=True, type=Path)
    args = parser.parse_args()
    root = args.root
    meta = read(root / "manifest.json")
    meta["config"] = read(root / "0-event.json")["config"]
    targets = read(root / "targets.json")
    if not meta.get("permanence_study") or len(targets["truth"]) != meta["fps"] * meta["seconds"]:
        raise ValueError("Expected a complete permanence study")
    frozen = read(args.controls / "manifest.json")
    for path, digest in meta["files"].items():
        if (
            path.endswith(
                ("calibration.json", "memory.py", "enrollment.py", "retrieval.py", "core.py")
            )
            and frozen["files"].get(path) != digest
        ):
            raise ValueError("Control code or calibration differs")
    controls = {
        split: contrast(
            read(args.controls / (split + "-fast.json")),
            read(args.controls / (split + "-deferred.json")),
        )
        for split in ("panel", "holdout")
    }
    trials = []
    for i, mode in enumerate(meta["order"]):
        name = f"{i}-{mode}"
        t = analyze(root, name, meta, targets)
        t["waits"] = audit_waits(root, name)
        trials.append(t)
    data = dict(
        trials=trials,
        controls=controls,
        device=meta["device"],
        seconds=meta["seconds"],
        fps=meta["fps"],
    )
    encoded = json.dumps(data, allow_nan=False, indent=2)
    (root / "summary.json").write_text(encoded, encoding="utf-8")
    page = Path(__file__).with_name("permanence.html").read_text(encoding="utf-8")
    (root / "report.html").write_text(
        page.replace("@DATA", encoded.replace("<", r"\u003c")), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
