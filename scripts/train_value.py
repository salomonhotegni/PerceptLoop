"""Fit one ridge model using only non-mandatory training decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
from study import sha, write

from perceptloop.value import FEATURES, SPLINE_FEATURES, spline, vector

REMOVE = {
    "linear": (),
    "timer": tuple(k for k in FEATURES if k not in ("bias", "gap")),
    "no_motion": ("motion", "local", "motion_gap"),
    "no_memory": ("memory",),
    "no_risk": ("risk", "risk_gap"),
    "spline": (),
}


def fit(x, y):
    # Penalize all slopes, leave intercept free.
    reg = np.eye(x.shape[1])
    reg[0, 0] = 0
    return np.linalg.solve(x.T @ x + reg, x.T @ y)


def train(root: Path, variant: str = "linear"):
    meta = json.loads((root / "manifest.json").read_text())
    path = root / "training.jsonl"
    spec = meta["spec"]
    names = set(spec["train"])
    if names & set(spec["val"]) or sha(path) != meta["training"] or len(names) < 2:
        raise ValueError("Invalid training split or digest")
    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["sequence"] not in names or r["hz"] not in spec["budgets"]:
            raise ValueError("Unexpected training example")
        f = r["features"]
        if not 0 < f["gap_ms"] < 500 - 1e-6:
            continue
        v = vector(
            f["motion"],
            f["local_fraction"],
            f["gap_ms"],
            f["uncertainty"],
            bool(f["memory_signal"]),
        )
        v = tuple(0.0 if k in REMOVE[variant] else x for k, x in zip(FEATURES, v, strict=True))
        rows.append((r["sequence"], spline(v) if variant == "spline" else v, r["targets"]["gain"]))
    groups, x, y = map(np.asarray, zip(*rows, strict=True))
    if set(groups) != names or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Incomplete or nonfinite training set")
    predictions = np.empty_like(y)
    baseline = np.empty_like(y)
    for name in sorted(names):
        held = groups == name
        predictions[held] = x[held] @ fit(x[~held], y[~held])
        baseline[held] = y[~held].mean()
    weights = fit(x, y)
    result = dict(
        schema=2 if variant == "spline" else 1,
        features=list(SPLINE_FEATURES if variant == "spline" else FEATURES),
        variant=variant,
        weights=weights.tolist(),
        threshold=float(np.median(np.clip(x @ weights, -1, 1))),
        training=meta["training"],
        samples=len(y),
        held_clip_rmse=float(np.sqrt(np.mean((predictions - y) ** 2))),
        mean_baseline_rmse=float(np.sqrt(np.mean((baseline - y) ** 2))),
    )
    write(root / ("model.json" if variant == "linear" else f"{variant}.json"), result)
    print(variant, result["samples"], result["held_clip_rmse"], result["mean_baseline_rmse"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--ablate", action="store_true")
    args = p.parse_args()
    for variant in REMOVE if args.ablate else ["linear"]:
        train(args.root, variant)
