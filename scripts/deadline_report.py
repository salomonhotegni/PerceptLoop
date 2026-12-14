"""Audit split latency and score annotated target coverage over all source frames."""

import argparse
import json
from collections import Counter, deque
from math import isclose, isfinite
from pathlib import Path

from sustained_report import audit, percentile

from perceptloop.async_detector import upper_cost
from perceptloop.tracking import iou


def coverage(targets, outputs, fps):
    counts = {}
    previous = {}
    segments = {}
    for i, (frame, label) in enumerate(zip(targets["truth"], targets["labels"], strict=True)):
        if frame["frame"] != i or len(frame["tracks"]) > 1:
            raise ValueError("Expected one annotated target at most")
        if not frame["tracks"]:
            continue
        target = frame["tracks"][0]
        key = (label, target["id"])
        segments.setdefault(key, Counter())
        record = counts.setdefault(
            label, dict(targets=0, covered=0, timely=0, linked=0, transitions=0, changes=0)
        )
        record["targets"] += 1
        if i not in outputs:
            continue
        age, tracks = outputs[i]
        candidates = [(iou(t["box"], target["box"]), t) for t in tracks if t["label"] == label]
        if not candidates:
            continue
        overlap, track = max(candidates, key=lambda x: x[0])
        if overlap < 0.5:
            continue
        record["covered"] += 1
        record["timely"] += int(age <= 1000 / fps)
        oid = track["object_id"]
        if oid is not None:
            record["linked"] += 1
            segments[key][oid] += 1
            if key in previous:
                record["transitions"] += 1
                record["changes"] += int(previous[key] != oid)
            previous[key] = oid
    total = {k: sum(r[k] for r in counts.values()) for k in next(iter(counts.values()))}
    # Each source clip has one target and its own distinct class. A replay
    # cut has a fresh segment ID. Require at least three linked outputs and
    # an absolute majority to describe a segment by one object ID.
    repeats = {}
    appearances = {}
    last = {}
    for (label, _), votes in segments.items():
        winner, n = votes.most_common(1)[0] if votes else (None, 0)
        current = winner if n >= 3 and n * 2 > sum(votes.values()) else None
        appearances.setdefault(label, []).append(current)
        stats = repeats.setdefault(label, dict(pairs=0, supported=0, same=0))
        if label in last:
            stats["pairs"] += 1
            if last[label] is not None and current is not None:
                stats["supported"] += 1
                stats["same"] += int(current == last[label])
        last[label] = current
    return dict(total=total, labels=counts, repeats=repeats, appearances=appearances)


def stages(done, requested, aware, deadline):
    parts = [done[k] for k in ("dispatch_ms", "primary_ms", "collection_ms")]
    crop = done["crop_ms"]
    veto = done["crop_veto"]
    if crop is not None:
        parts.append(crop)
    reserve = done["crop_reserve_ms"]
    if (
        any(not isfinite(x) or x < 0 for x in parts)
        or not isclose(sum(parts), done["delivery_ms"], abs_tol=1e-5)
        or not isclose(done["primary_ms"] + (crop or 0), done["inference_ms"], abs_tol=1e-5)
        or int(crop is not None) + int(veto) != int(requested)
        or (reserve is not None) != (requested and aware)
        or (
            reserve is not None
            and (
                not isfinite(reserve)
                or reserve < 0
                or veto != (sum(parts[:2]) + reserve >= deadline)
            )
        )
        or (done["delivery_ms"] > deadline + 1e-6 and not done["stale"])
    ):
        raise ValueError("Inconsistent deadline telemetry")


def replay_gate(jobs, deadline, aware):
    """Score only requested crops, retaining each trial's actual timing history."""
    crops = deque(maxlen=32)
    pickup = deque(maxlen=32)
    idle = 0
    counts = dict(veto_stale=0, veto_timely=0, keep_stale=0, keep_timely=0)
    for job in jobs:
        if job["crop_ms"] is not None or job["crop_veto"]:
            forecast = (upper_cost(crops) or job["primary_ms"]) + upper_cost(pickup)
            veto = job["dispatch_ms"] + job["primary_ms"] + forecast >= deadline
            if aware:
                if (
                    not isclose(forecast, job["crop_reserve_ms"], abs_tol=1e-5)
                    or veto != job["crop_veto"]
                ):
                    raise ValueError("Noncausal crop reserve")
            else:
                counts[
                    ("veto_" if veto else "keep_") + ("stale" if job["stale"] else "timely")
                ] += 1
        if job["crop_ms"] is not None:
            crops.append(job["crop_ms"])
            idle = 0
        else:
            idle += 1
            if idle >= 32:
                crops.clear()
        pickup.append(job["collection_ms"])
    return None if aware else counts


def delivery_metrics(jobs, result):
    event = result["config"]["event_driven"]
    wakeups = result["event_wakeups"]
    early = sum(job["between_frames"] for job in jobs)
    if (
        early != result["between_frames"]
        or not event
        and (early or wakeups)
        or not 0 <= wakeups <= result["captured"] + result["inferred"] + 1
    ):
        raise ValueError("Invalid wakeup accounting")
    for job in jobs:
        applied = job["applied_ms"]
        output = job["output_ms"]
        if (
            (applied is None) != job["stale"]
            or (output is None) != (job["stale"] or job is result["drained"])
            or applied is not None
            and (not isfinite(applied) or applied < job["delivery_ms"])
            or output is not None
            and (not isfinite(output) or output < applied)
        ):
            raise ValueError("Inconsistent correction timing")
    stats = {}
    for key in ("applied_ms", "output_ms"):
        values = [j[key] for j in jobs if j[key] is not None]
        stats[key] = dict(
            n=len(values),
            p50=percentile(values, 50),
            p95=percentile(values),
            p99=percentile(values, 99),
        )
    return dict(
        between=early,
        wakeups=wakeups,
        process_cpu_pct=100 * result["process_cpu_seconds"] / result["seconds"],
        **stats,
    )


def analyze(root, name, meta, targets):
    trial = audit(root, name, meta)
    result = json.loads((root / (name + ".json")).read_text())
    requested = set()
    jobs = []
    outputs = {}
    with (root / (name + ".jsonl")).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["recovery_box"] is not None:
                requested.add(row["frame"])
            if row["completion"]:
                jobs.append(row["completion"])
            outputs[row["frame"]] = row["end_to_end_ms"], row["tracks"]
    if result["drained"]:
        jobs.append(result["drained"])
    aware = bool(meta.get("event_study")) or name.endswith("aware")
    for job in jobs:
        stages(job, job["frame"] in requested, aware, meta["deadline_study"])
    if meta.get("event_study"):
        trial.update(delivery_metrics(jobs, result))
    crops = sum(j["crop_ms"] is not None for j in jobs)
    if (
        crops != result["recovery_calls"]
        or len(requested) != crops + result["crop_vetoes"]
        or trial["passes"] != len(jobs) + crops
    ):
        raise ValueError("Pass count mismatch")
    trial.update(
        gate=replay_gate(jobs, meta["deadline_study"], aware),
        first=jobs[0],
        subsequent95=percentile([job["delivery_ms"] for job in jobs[1:]]),
        subsequent_stale=sum(job["stale"] for job in jobs[1:]),
        stale_after_minute=sum(j["stale"] and j["frame"] >= 60 * meta["fps"] for j in jobs),
        stale_primary_over_deadline=sum(
            j["stale"] and j["primary_ms"] > meta["deadline_study"] for j in jobs
        ),
        coverage=coverage(targets, outputs, meta["fps"]),
        crops=crops,
        vetoes=result["crop_vetoes"],
        deferred=result["reasons"].get("defer_latency", 0),
        accepted=result["accepted"],
        detector_ms=result["detector_ms"],
        seconds=result["seconds"],
        preflight=result["recovery_reasons"].get("deadline", 0),
    )
    trial["stages"] = {}
    for key in ("dispatch_ms", "primary_ms", "crop_ms", "collection_ms", "delivery_ms"):
        values = [j[key] for j in jobs if j[key] is not None]
        trial["stages"][key] = dict(
            n=len(values),
            p50=percentile(values, 50),
            p95=percentile(values),
            p99=percentile(values, 99),
        )
    for w in trial["windows"]:
        subset = [
            j
            for j in jobs
            if int(j["frame"] // (meta["fps"] * 10)) == int((w["seconds"] - 1) // 10)
        ]
        w["delivery95"] = percentile([j["delivery_ms"] for j in subset])
        w["stale"] = sum(j["stale"] for j in subset)
        if meta.get("event_study"):
            for key in ("collection_ms", "applied_ms", "output_ms"):
                w[key] = percentile([j[key] for j in subset if j[key] is not None])
    return trial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    meta = json.loads((root / "manifest.json").read_text())
    event = meta.get("event_study", False)
    first = "0-poll.json" if event else "0-baseline.json"
    meta["config"] = json.loads((root / first).read_text())["config"]
    targets = json.loads((root / "targets.json").read_text())
    if not meta["deadline_study"] or len(targets["truth"]) != meta["fps"] * meta["seconds"]:
        raise ValueError("Invalid trial or targets")
    trials = [analyze(root, f"{i}-{mode}", meta, targets) for i, mode in enumerate(meta["order"])]
    data = dict(
        event=event,
        trials=trials,
        deadline=meta["deadline_study"],
        fps=meta["fps"],
        seconds=meta["seconds"],
        device=meta["device"],
    )
    encoded = json.dumps(data, allow_nan=False, indent=2)
    (root / "summary.json").write_text(encoded, encoding="utf-8")
    page = Path(__file__).with_name("deadline.html").read_text(encoding="utf-8")
    (root / "report.html").write_text(
        page.replace("@DATA", encoded.replace("<", r"\u003c")), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
