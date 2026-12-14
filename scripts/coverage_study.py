"""Audit coverage on the frozen restart panel with paired full and crop passes."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from calibration_data import EVAL, sequences
from gallery_study import panel, window
from study import sha, write

from perceptloop.core import settings
from perceptloop.inference import SSDLite, doctor, recovery_box, supplement
from perceptloop.recovery import RecoveryPlanner
from perceptloop.scheduling import Load
from perceptloop.tracking import iou

STAGES = ("absent", "no_class", "poor_overlap", "unconfirmed", "unlinked", "covered")


def stage(gt, label, dets, tracks, links):
    if gt is None:
        return 0
    boxes = [d.box for d in dets if d.label == label]
    if not boxes:
        return 1
    if not any(iou(box, gt) >= 0.5 for box in boxes):
        return 2
    measured = [
        s for s in tracks if s.measurement and s.label == label and iou(s.measurement, gt) >= 0.5
    ]
    if not any(s.confirmed for s in measured):
        return 3
    return 5 if any(s.id in links for s in measured) else 4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--selective", action="store_true")
    parser.add_argument("--prior", type=Path, default=Path("runs/confidence14"))
    parser.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True)
    prior = args.prior
    meta = json.loads((prior / "manifest.json").read_text())
    old = json.loads((prior / "restart.json").read_text())["calibrated"]["trials"]
    cal = prior / "calibration.json"
    hashes = json.loads((prior / "restart_manifest.json").read_text())["files"]
    if sha(cal) != next(v for k, v in hashes.items() if k.endswith("calibration.json")):
        raise ValueError("Calibration changed")
    seqs, ids = sequences(args.data, EVAL)
    if any(s.digest != meta["inputs"][n] for n, s in seqs.items()):
        raise ValueError("Dataset changed")
    model = SSDLite(settings("local_4gb", device=meta["device"], appearance="hybrid"))
    files = [
        Path(__file__),
        Path("scripts/gallery_study.py"),
        Path("scripts/calibration_data.py"),
        cal,
        prior / "restart.json",
        *Path("src/perceptloop").glob("*.py"),
    ]
    write(
        root / "manifest.json",
        dict(
            environment=doctor(),
            groups=EVAL,
            inputs={n: s.digest for n, s in seqs.items()},
            files={str(f): sha(f) for f in files},
        ),
    )
    base, extra = {}, {}
    times = []
    service = {}
    for _ in range(5):
        model.predict(np.zeros((480, 854, 3), np.uint8))
    for name, seq in seqs.items():
        for side in (0, 1):
            for i in window(seq, side, True):
                image = cv2.imread(
                    str(seq.paths[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
                )
                start = perf_counter()
                ds = model.predict(image)
                mid = perf_counter()
                box = recovery_box(image)
                merged = supplement(model, image, ds, box) if box else ds
                end = perf_counter()
                times.append([(mid - start) * 1000, (end - start) * 1000])
                service[name, i] = times[-1]
                base[name, i] = ds
                extra[name, i] = merged
                if model.device != meta["device"]:
                    raise RuntimeError("Device fallback")
        print(name, flush=True)
    write(
        root / "timing.json",
        dict(
            frames=len(times),
            median_ms=np.median(times, axis=0).tolist(),
            p95_ms=np.percentile(times, 95, axis=0).tolist(),
            gpu=model.memory(),
        ),
    )
    modes = [("baseline", base), ("recovery", extra)]
    if args.selective:
        modes.append(("selective", base))
    choices = []

    def factory():
        planner = RecoveryPlanner(settings("local_4gb", selective_recovery=True))

        def select(image, t, tracker, memory, dets, name, i):
            start = perf_counter()
            box, reason = planner.choose(image, t, tracker, memory, Load(), 0)
            merged = supplement(model, image, dets, box, require_interior=True) if box else dets
            elapsed = 1000 * (perf_counter() - start)
            if model.device != meta["device"]:
                raise RuntimeError("Device fallback")
            primary, center = service[name, i]
            choices.append(
                dict(
                    name=name,
                    frame=i,
                    box=box,
                    reason=reason,
                    ms=[primary, center, primary + elapsed],
                )
            )
            return merged

        return select

    for key, cache in modes:
        windows = []

        def audit(name, side, windows=windows):
            frames = []
            windows.append(dict(name=name, side=side, frames=frames))

            def record(*args):
                frames.append(stage(*args))

            return record

        counts = Counter()
        row = panel(
            EVAL,
            "adaptive",
            0,
            0.96,
            seqs,
            ids,
            cache,
            root,
            True,
            counts,
            match_calibration=str(cal),
            audit=audit,
            supplement_factory=factory if key == "selective" else None,
        )
        if key == "selective":
            costs = np.array([c["ms"] for c in choices])
            write(
                root / "choices.json",
                dict(
                    choices=choices,
                    mean_ms=costs.mean(axis=0).tolist(),
                    median_ms=np.median(costs, axis=0).tolist(),
                    p95_ms=np.percentile(costs, 95, axis=0).tolist(),
                    reasons=dict(Counter(c["reason"] for c in choices)),
                ),
            )
        refs = {}
        queries = []
        for w in windows:
            w["stage"] = STAGES[max(w["frames"])]
            if w["side"]:
                queries.append(w)
            else:
                refs[w["name"]] = w
        for prev, t, q in zip(old, row["trials"], queries, strict=True):
            if key == "baseline" and any(prev[k] != v for k, v in t.items()):
                raise ValueError("Baseline changed")
            t["reference_stage"] = refs[t["reference"]]["stage"]
            t["query_stage"] = q["stage"]
            if (
                q["name"] != t["query"]
                or (t["reference_stage"] == "covered") != t["reference_found"]
                or (t["query_stage"] == "covered") != t["query_found"]
            ):
                raise ValueError("Audit mismatch")
        print(key, {k: v for k, v in row.items() if k != "trials"}, counts, flush=True)
        write(
            root / f"{key}.json", dict(**row, events=dict(counts), windows=windows, stages=STAGES)
        )


if __name__ == "__main__":
    main()
