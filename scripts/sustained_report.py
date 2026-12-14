"""Audit complete paced traces and build a local time-series report."""

import argparse
import json
from pathlib import Path

import numpy as np
from sustained import check_bounds, verify


def percentile(values, p=95):
    return round(float(np.percentile(values, p)), 3) if values else None


def summarize(rows, frames, fps):
    resources = [r["resources"] for r in rows if r["resources"]]
    ages = [r["end_to_end_ms"] for r in rows]
    updates = [r["memory_update_ms"] for r in rows if r["memory_update_ms"] is not None]
    rss = [s["rss_mib"] for s in resources]

    def peak(key):
        return max((s[key] for s in resources if key in s), default=None)

    return dict(
        processed=len(rows),
        dropped=frames - len(rows),
        late=sum(x > 1000 / fps for x in ages),
        age95=percentile(ages),
        age99=percentile(ages, 99),
        memory95=percentile(updates),
        updates=len(updates),
        rss=percentile(rss, 50),
        peak_rss=peak("rss_mib"),
        reserved=peak("reserved_mib"),
        allocated=peak("allocated_mib"),
        allocator_samples=sum("reserved_mib" in s for s in resources),
        min_free=min((s["free_mib"] for s in resources if "free_mib" in s), default=None),
        cpu=percentile([s["process_cpu_pct"] for s in resources], 50),
        samples=len(resources),
        inferred=sum(r["detect"] for r in rows),
    )


def audit(root, name, meta):
    row = json.loads((root / (name + ".json")).read_text())
    fps = meta["fps"]
    frames = meta["seconds"] * fps
    fast = name.endswith("fast") or bool(meta.get("deadline_study"))
    verify(row, frames, meta["device"], fast)
    changes = {"fast_retrieval": fast}
    if meta.get("deadline_study"):
        changes.update(deadline_aware=name.endswith("aware"), deadline_ms=meta["deadline_study"])
    if meta.get("event_study"):
        changes.update(deadline_aware=True, event_driven=name.endswith("event"))
    if meta.get("permanence_study"):
        changes.update(event_driven=True, defer_identity=name.endswith("deferred"))
    if "config" in meta and row["config"] != (meta["config"] | changes):
        raise ValueError("Unmatched configurations")
    trace = []
    delays = []
    previous = -1
    with (root / (name + ".jsonl")).open() as stream:
        for line in stream:
            r = json.loads(line)
            if not previous < r["frame"] < frames:
                raise ValueError("Invalid trace order")
            previous = r["frame"]
            if r["resources"]:
                check_bounds(r["lifecycle"], row["config"], r.get("retrieval_cache"))
            if r["resources"] and fast and "retrieval_cache" not in r:
                raise ValueError("Missing sampled cache counters")
            accepted = r["completion"] is not None and not r["completion"]["stale"]
            if accepted != (r["memory_update_ms"] is not None):
                raise ValueError("Missing or repeated association timing")
            if r["completion"]:
                delays.append(r["completion"])
            trace.append(
                {
                    key: r.get(key)
                    for key in (
                        "frame",
                        "end_to_end_ms",
                        "memory_update_ms",
                        "resources",
                        "detect",
                        "lifecycle",
                        "retrieval_cache",
                    )
                }
            )
    if row["drained"]:
        delays.append(row["drained"])
    if (
        [r["frame"] for r in trace if r["detect"]] != [d["frame"] for d in delays]
        or sum(d["stale"] for d in delays) != row["stale"]
        or len(trace) != row["processed"]
    ):
        raise ValueError("Incomplete trace")
    windows = []
    width = 10 * fps
    cursor = 0
    for start in range(0, frames, width):
        stop = min(start + width, frames)
        first = cursor
        while cursor < len(trace) and trace[cursor]["frame"] < stop:
            cursor += 1
        part = trace[first:cursor]
        sample = next((r for r in reversed(part) if r["resources"]), {})
        windows.append(
            dict(
                seconds=stop / fps,
                storage=sample.get("lifecycle"),
                cache=sample.get("retrieval_cache"),
                **summarize(part, stop - start, fps),
            )
        )
    return dict(
        name=name,
        windows=windows,
        delivery95=percentile([d["delivery_ms"] for d in delays]),
        stale=row["stale"],
        passes=row["detector_passes"],
        gpu=row["gpu"],
        cache=row.get("retrieval_cache"),
        storage=row["lifecycle"],
        events=row["memory_events"],
        **summarize(trace, frames, fps),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    meta = json.loads((root / "manifest.json").read_text())
    base = json.loads((root / "0-scalar.json").read_text())["config"]
    device = base["device"]
    meta["config"] = base
    meta["device"] = device
    trials = [audit(root, f"{i}-{mode}", meta) for i, mode in enumerate(meta["order"])]
    life = json.loads((root / "lifecycle.json").read_text())
    del life["events"]
    data = dict(trials=trials, device=device, seconds=meta["seconds"], fps=meta["fps"], life=life)
    encoded = json.dumps(data, allow_nan=False, indent=2)
    (root / "summary.json").write_text(encoded, encoding="utf-8")
    page = Path(__file__).with_name("sustained.html").read_text(encoding="utf-8")
    (root / "report.html").write_text(
        page.replace("@DATA", encoded.replace("<", r"\u003c")), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
