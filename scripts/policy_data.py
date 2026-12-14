"""Export split-safe imitation examples using only pre-action features."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def example(row: dict, sequence: str) -> dict:
    features = {
        k: row[k]
        for k in (
            "motion",
            "local_fraction",
            "gap_ms",
            "full_gap_ms",
            "uncertainty",
            "cost_ms",
            "spacing_ms",
            "memory_signal",
        )
    }
    features.update({k: row["load"][k] for k in ("queue_fraction", "free_mib", "gpu_pct")})
    return dict(
        sequence=sequence,
        frame=row["frame"],
        features=features,
        action="detect" if row["detect"] else "predict",
    )


def export(root: Path) -> dict:
    spec = json.loads((root / "manifest.json").read_text())["spec"]
    train = json.loads((root / "train.json").read_text())
    winner = json.loads((root / "selection.json").read_text())["winner"]
    if train.keys() != spec["train"].keys() or set(train) & set(spec["val"]):
        raise ValueError("Invalid training split")
    counts = Counter()
    path = root / "imitation.jsonl"
    with path.open("x") as out:
        for name in sorted(train):
            report = train[name][winner]
            trace = root / "train" / name / f"{winner}.jsonl"
            if hashlib.sha256(trace.read_bytes()).hexdigest() != report["trace_sha256"]:
                raise ValueError("Changed source trace")
            n = 0
            with trace.open() as f:
                for line in f:
                    sample = example(json.loads(line), name)
                    if sample["frame"] != n:
                        raise ValueError("Noncontiguous trace")
                    counts[sample["action"]] += 1
                    out.write(json.dumps(sample, allow_nan=False) + "\n")
                    n += 1
            if n != report["frames"]:
                raise ValueError("Incomplete trace")
    meta = dict(
        schema=1,
        split="train",
        teacher=winner,
        groups=sorted(train),
        actions=counts,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    with (root / "imitation.json").open("x") as f:
        json.dump(meta, f, indent=2)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    print(export(p.parse_args().study))
