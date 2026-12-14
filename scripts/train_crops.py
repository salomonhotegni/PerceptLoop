"""Fit within-frame ridge preferences using annotated training clips only."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from calibration_data import EVAL, FIT, sequences
from gallery_study import targets, window
from study import sha, write

from perceptloop.core import settings
from perceptloop.crop_ranker import FEATURES, SCHEMA, CropRanker, candidates, features
from perceptloop.inference import SSDLite, doctor, recovery_box, supplement
from perceptloop.tracking import iou

HOLDOUT = [
    (n,)
    for n in (
        "bear",
        "bus",
        "boat",
        "elephant",
        "horsejump-low",
        "train",
        "planes-water",
        "soccerball",
        "sheep",
    )
]


def fit(xs, ys):
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if (
        x.ndim != 3
        or x.shape[:2] != y.shape
        or x.shape[2] != len(FEATURES)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.any(np.ptp(y, axis=1) > 0)
    ):
        raise ValueError("Need finite, informative candidate comparisons")
    x = (x - x.mean(axis=1, keepdims=True)).reshape(-1, len(FEATURES))
    y = (y - y.mean(axis=1, keepdims=True)).ravel()
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)


def quality(ds, label, truth):
    return max((iou(d.box, truth) for d in ds if d.label == label), default=0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True)
    names = targets(FIT + EVAL + HOLDOUT)
    if len(set(names)) != len(names):
        raise ValueError("Split overlap")
    seqs, ids = sequences(args.data, FIT)
    model = SSDLite(settings("local_4gb", device=args.device))
    xs, ys = [], []
    summary = {}
    for name, seq in seqs.items():
        start = len(ys)
        for side in (0, 1):
            previous = None
            for i in window(seq, side, True):
                image = cv2.imread(
                    str(seq.paths[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
                )
                current = cv2.cvtColor(
                    cv2.resize(image, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
                )
                truth = seq.truth[i].get(ids.get(name, [1])[0])
                center = recovery_box(image)
                if truth and center:
                    primary = model.predict(image)
                    before = quality(primary, seq.label, truth)
                    if before < 0.5:
                        boxes = candidates(image.shape[:2], center)
                        after = [
                            quality(
                                supplement(model, image, primary, b, require_interior=True),
                                seq.label,
                                truth,
                            )
                            for b in boxes
                        ]
                        xs.append(features(image.shape[:2], current, previous, boxes))
                        ys.append([max(0.0, q - before) + float(q >= 0.5) for q in after])
                previous = current
                if model.device != args.device:
                    raise RuntimeError("Device fallback")
        summary[name] = dict(
            missed=len(ys) - start, informative=sum(max(v) > min(v) for v in ys[start:])
        )
        print(name, summary[name], flush=True)
    weights = fit(xs, ys)
    path = root / "crop.json"
    write(path, dict(schema=SCHEMA, features=FEATURES, weights=weights.tolist()))
    CropRanker.load(str(path))
    write(
        root / "training.json",
        dict(
            environment=doctor(),
            device=args.device,
            inputs={n: s.digest for n, s in seqs.items()},
            summary=summary,
            model=sha(path),
            files={
                str(p): sha(p) for p in (Path(__file__), Path("src/perceptloop/crop_ranker.py"))
            },
        ),
    )
    print(weights)


if __name__ == "__main__":
    main()
