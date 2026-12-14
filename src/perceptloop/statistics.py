"""Sequence-level statistics. Frames within a video are not independent replicates."""

from collections.abc import Mapping

import numpy as np


def paired_interval(
    a: Mapping[str, float], b: Mapping[str, float], seed: int, repeats: int
) -> dict:
    if a.keys() != b.keys() or len(a) < 2 or repeats < 1:
        raise ValueError("Need at least two aligned sequences and positive resamples")
    delta = np.array([a[n] - b[n] for n in sorted(a)])
    if not np.all(np.isfinite(delta)):
        raise ValueError("Invalid paired observation")
    rng = np.random.default_rng(seed)
    means = rng.choice(delta, (repeats, len(delta))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return dict(n=len(a), delta=float(delta.mean()), low=float(low), high=float(high))


def summarize(rows: dict[str, dict[str, dict]]) -> dict:
    if not rows:
        raise ValueError("No sequences")
    policies = next(iter(rows.values())).keys()
    if any(v.keys() != policies for v in rows.values()):
        raise ValueError("Incomplete paired policy panel")
    summary = {}
    for policy in sorted(policies):
        samples = [row[policy] for row in rows.values()]
        avg = {
            key: float(np.mean([r[key] for r in samples]))
            for key in (
                "HOTA",
                "IDF1",
                "call_fraction",
                "p95_ms",
                "cost_ms_per_s",
                "rss_mib",
                "vram_mib",
            )
        }
        summary[policy] = avg | {k: sum(r[k] for r in samples) for k in ("calls", "frames", "IDSW")}
    for r in summary.values():
        r["pareto"] = not any(
            q["call_fraction"] <= r["call_fraction"]
            and q["HOTA"] >= r["HOTA"]
            and (q["call_fraction"] < r["call_fraction"] or q["HOTA"] > r["HOTA"])
            for q in summary.values()
        )
    return summary


def choose(summary: dict, penalty: float) -> str:
    if not summary or not 0 <= penalty <= 1:
        raise ValueError("Invalid search")
    return min(
        summary,
        key=lambda k: (
            -(summary[k]["HOTA"] - penalty * summary[k]["call_fraction"]),
            summary[k]["call_fraction"],
            k,
        ),
    )
