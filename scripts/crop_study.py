"""Paired, pass-matched placement and timing controls plus closed-loop rollout."""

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
from train_crops import HOLDOUT

from perceptloop.core import settings
from perceptloop.crop_ranker import CropRanker
from perceptloop.inference import SSDLite, doctor, recovery_box, supplement
from perceptloop.recovery import RecoveryPlanner
from perceptloop.scheduling import Load
from perceptloop.tracking import iou

MODES = ("heuristic", "center", "periodic", "ranked", "rollout")


def periodic(n, k):
    if not 0 <= k <= n:
        raise ValueError("Invalid pass count")
    return {(2 * j + 1) * n // (2 * k) for j in range(k)}


def compare(schedule, actual, mode):
    if len(schedule) != len(actual):
        raise ValueError("Window mismatch")
    for a, b in zip(schedule, actual, strict=True):
        if [(x["name"], x["frame"]) for x in a] != [(x["name"], x["frame"]) for x in b]:
            raise ValueError("Input order changed")
        left = [bool(x["box"]) for x in a]
        right = [bool(x["box"]) for x in b]
        if mode != "rollout" and (
            sum(left) != sum(right) or (mode != "periodic" and left != right)
        ):
            raise ValueError("Unmatched budget")


def evaluate(groups, seqs, ids, root, cal, path, model, device, split):
    base = {}
    costs = {}
    crops = {}
    for group in groups:
        for name in group:
            seq = seqs[name]
            for side in (0, 1):
                for i in window(seq, side, True):
                    image = cv2.imread(
                        str(seq.paths[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
                    )
                    if recovery_box(image) is None:
                        raise ValueError("Expected rectangular input")
                    start = perf_counter()
                    base[name, i] = model.predict(image)
                    costs[name, i] = (perf_counter() - start) * 1000
                    if model.device != device:
                        raise RuntimeError("Device fallback")
    print(split, "primary frames", len(base), flush=True)
    ranker = CropRanker.load(str(path))
    schedule = []
    for mode in MODES:
        windows = []
        totals = Counter()

        def factory(mode=mode, windows=windows, totals=totals, schedule=schedule):
            rows = []
            locked = schedule[len(windows)] if schedule else []
            positions = periodic(len(locked), sum(bool(c["box"]) for c in locked))
            windows.append(rows)
            planner = RecoveryPlanner(
                settings(
                    "local_4gb",
                    selective_recovery=True,
                    crop_model=str(path) if mode == "rollout" else None,
                )
            )
            previous = None

            def select(image, t, tracker, memory, dets, name, i):
                nonlocal previous
                j = len(rows)
                proposed = None
                start = perf_counter()
                if mode in ("heuristic", "rollout"):
                    box, reason = planner.choose(image, t, tracker, memory, Load(), 0)
                    proposed = planner.proposal
                elif mode == "periodic":
                    box = recovery_box(image) if j in positions else None
                    reason = "periodic"
                else:
                    proposed = locked[j]["box"]
                    reason = locked[j]["reason"]
                    box = None
                    if mode == "ranked":
                        current = cv2.cvtColor(
                            cv2.resize(image, (96, 54), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY,
                        )
                        if proposed:
                            box = ranker.select(image.shape[:2], current, previous, proposed)
                        previous = current
                    elif proposed:
                        box = recovery_box(image)
                planning_ms = (perf_counter() - start) * 1000
                merged = dets
                cost = costs[name, i]
                if box:
                    key = (name, i, box)
                    if key not in crops:
                        start = perf_counter()
                        crop = supplement(model, image, dets, box, require_interior=True)
                        crops[key] = crop, (perf_counter() - start) * 1000
                        if model.device != device:
                            raise RuntimeError("Device fallback")
                    merged, ms = crops[key]
                    cost += ms
                rows.append(
                    dict(
                        name=name,
                        frame=i,
                        box=box,
                        proposal=proposed,
                        reason=reason,
                        ms=cost,
                        planning_ms=planning_ms,
                    )
                )
                return merged

            return select

        def audit(name, side, totals=totals):
            def record(gt, label, dets, tracks, links):
                if gt is None:
                    return
                totals["visible"] += 1
                totals["detected"] += int(
                    any(d.label == label and iou(d.box, gt) >= 0.5 for d in dets)
                )
                totals["tracked"] += int(
                    any(
                        s.label == label
                        and s.id in links
                        and s.measurement
                        and iou(s.measurement, gt) >= 0.5
                        for s in tracks
                    )
                )

            return record

        row = panel(
            groups,
            "adaptive",
            0,
            0.96,
            seqs,
            ids,
            base,
            root,
            True,
            match_calibration=str(cal),
            supplement_factory=factory,
            audit=audit,
        )
        if mode == "heuristic":
            schedule = windows
        compare(schedule, windows, mode)
        rows = [r for w in windows for r in w]
        summary = dict(
            requests=len(rows),
            extra=sum(bool(r["box"]) for r in rows),
            moved=sum(bool(r["proposal"]) and r["box"] != r["proposal"] for r in rows),
            mean_ms=float(np.mean([r["ms"] for r in rows])),
            planner_ms=float(np.mean([r["planning_ms"] for r in rows])),
            **totals,
        )
        write(root / f"{split}-{mode}.json", dict(**row, **summary, windows=windows))
        print(
            split,
            mode,
            summary,
            row["positive_coverage"],
            row["negative_coverage"],
            row["correct"],
            row["false_merges"],
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--prior", type=Path, default=Path("runs/confidence14"))
    parser.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    args = parser.parse_args()
    root = args.root
    path = root / "crop.json"
    train = json.loads((root / "training.json").read_text())
    cal = args.prior / "calibration.json"
    prior = json.loads((args.prior / "restart_manifest.json").read_text())
    if sha(path) != train["model"] or sha(cal) != next(
        v for k, v in prior["files"].items() if k.endswith("calibration.json")
    ):
        raise ValueError("Model or calibration changed")
    seqs, ids = sequences(args.data, EVAL + HOLDOUT)
    if set(train["inputs"]) & set(seqs) or set(train["inputs"].values()) & {
        s.digest for s in seqs.values()
    }:
        raise ValueError("Training overlap")
    files = [
        Path(__file__),
        Path("scripts/train_crops.py"),
        Path("scripts/gallery_study.py"),
        Path("scripts/calibration_data.py"),
        cal,
        path,
        *Path("src/perceptloop").glob("*.py"),
    ]
    write(
        root / "evaluation.json",
        dict(
            environment=doctor(),
            inputs={n: s.digest for n, s in seqs.items()},
            files={str(p): sha(p) for p in files},
            panel=EVAL,
            holdout=HOLDOUT,
        ),
    )
    device = train["device"]
    model = SSDLite(settings("local_4gb", device=device, appearance="hybrid"))
    for _ in range(5):
        model.predict(np.zeros((480, 854, 3), np.uint8))
    for split, groups in (("holdout", HOLDOUT), ("panel", EVAL)):
        evaluate(groups, seqs, ids, root, cal, path, model, device, split)


if __name__ == "__main__":
    main()
