"""Freeze a pair-weighted confidence table, score it and replay matched restarts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
from calibration_data import EVAL, FIT, sequences
from gallery_study import TEST, panel, targets, window
from study import sha, write

from perceptloop.calibration import CUTS, VERSION, Calibration, bucket
from perceptloop.core import settings
from perceptloop.inference import SSDLite, doctor


def counts(rows, groups):
    expected = [(a, b) for group in groups for a in group for b in group]
    if [(r["reference"], r["query"]) for r in rows] != expected:
        raise ValueError("Unexpected pair ordering or split")
    table = [[0, 0] for _ in range(len(CUTS) + 1)]
    for row in rows:
        for i in {bucket(x) for x in row["scores"]}:
            table[i][int(row["reference"] != row["query"])] += 1
    return table


def reliability(rows, cal):
    table = counts(rows, EVAL)
    total = error = loss = raw_loss = 0
    bins = []
    for i, ((yes, no), floor) in enumerate(zip(table, (0.0, *CUTS), strict=True)):
        p = cal.estimate(floor)
        bins.append(dict(floor=floor, positive=yes, negative=no, estimate=p))
        if p is None:
            continue
        total += yes + no
        error += abs(yes - p * (yes + no))
        loss += yes * (1 - p) ** 2 + no * p**2
        for row in rows:
            scores = [s for s in row["scores"] if bucket(s) == i]
            if scores:
                y = int(row["reference"] == row["query"])
                raw_loss += sum((s - y) ** 2 for s in scores) / len(scores)
    return dict(
        bins=bins,
        votes=total,
        ece=error / total if total else None,
        brier=loss / total if total else None,
        raw_brier=raw_loss / total if total else None,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    args = parser.parse_args()
    root = args.root
    manifest = json.loads((root / "manifest.json").read_text())
    seqs, ids = sequences(args.data, FIT + EVAL)
    if manifest["inputs"] != {n: s.digest for n, s in seqs.items()} or set(targets(FIT)) & set(
        targets(EVAL)
    ):
        raise ValueError("Dataset changed or split overlap")
    path = root / "calibration.json"
    write(
        path, dict(version=VERSION, counts=counts(json.loads((root / "fit.json").read_text()), FIT))
    )
    cal = Calibration.load(path)
    metrics = reliability(json.loads((root / "evaluation.json").read_text()), cal)
    write(root / "reliability.json", metrics)
    print(metrics, flush=True)
    device = manifest["device"]
    model = SSDLite(settings("local_4gb", device=device, appearance="hybrid"))
    files = [
        Path(__file__),
        Path("scripts/gallery_study.py"),
        path,
        root / "fit.json",
        root / "evaluation.json",
        *Path("src/perceptloop").glob("*.py"),
    ]
    write(
        root / "restart_manifest.json",
        dict(
            environment=doctor(),
            files={str(f): sha(f) for f in files},
            cutoff=settings("local_4gb").min_match_confidence,
        ),
    )
    detections = {}
    for name in targets(EVAL):
        seq = seqs[name]
        for side in (0, 1):
            for i in window(seq, side, True):
                detections[name, i] = model.predict(
                    cv2.imread(str(seq.paths[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                )
        if model.device != device:
            raise RuntimeError("Device fallback")
    results = {}
    for key in ("color", "adaptive", "calibrated"):
        events = Counter()
        row = panel(
            EVAL,
            "adaptive" if key == "calibrated" else key,
            0,
            0.96,
            seqs,
            ids,
            detections,
            root,
            True,
            events,
            match_calibration=str(path) if key == "calibrated" else None,
        )
        original = {(a, b) for g in TEST for a in g for b in g}
        for t in row["trials"]:
            t["original"] = (t["reference"], t["query"]) in original
        results[key] = dict(**row, events=dict(events))
        print(key, {k: v for k, v in results[key].items() if k != "trials"}, flush=True)
    write(root / "restart.json", results)


if __name__ == "__main__":
    main()
