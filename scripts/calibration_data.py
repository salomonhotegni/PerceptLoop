"""Build disjoint detector-box calibration and evaluation samples on local DAVIS."""

import argparse
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import yaml
from gallery_study import CALIBRATION, TEST, targets
from study import sha, write

from perceptloop.core import settings
from perceptloop.datasets import davis
from perceptloop.inference import SSDLite, doctor
from perceptloop.memory import descriptor
from perceptloop.tracking import iou

FIT = [(*g, "dogs-jump") if "dog-agility" in g else g for g in CALIBRATION]
EXTRA = {
    "car-roundabout": ("rallye", "night-race"),
    "bmx-bumps": ("bmx-trees",),
    "mbike-trick": ("motocross-bumps",),
}
EVAL = [g + EXTRA.get(g[0], ()) for g in TEST]


def sequences(data, groups):
    labels, ids = {}, {}
    for config in ("davis", "value", "robust"):
        spec = yaml.safe_load(Path(f"configs/experiments/{config}.yaml").read_text())
        for split in ("train", "val", "holdout"):
            labels.update(spec.get(split, {}))
        ids.update(spec.get("ids", {}))
    names = targets(groups)
    seqs = {n: davis(data, n, labels[n], fps=24, ids=(ids.get(n, [1])[0],)) for n in names}
    if len({s.digest for s in seqs.values()}) != len(names) or any(
        len({labels[n] for n in g}) != 1 for g in groups
    ):
        raise ValueError("Duplicate sequence or mixed labels")
    return seqs, ids


def pairs(model, seqs, groups, device):
    samples = {}
    for name in targets(groups):
        seq = seqs[name]
        for side in (0, 1):
            views = []
            n = len(seq.paths)
            for i in np.linspace(
                (n * side) // 2, n * (side + 1) // 2 - 1, min(10, n // 2), dtype=int
            ):
                if not seq.truth[i]:
                    continue
                image = cv2.imread(
                    str(seq.paths[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
                )
                truth = next(iter(seq.truth[i].values()))
                candidates = [
                    d
                    for d in model.predict(image)
                    if d.label == seq.label and d.confidence >= 0.55 and iou(d.box, truth) >= 0.5
                ]
                if model.device != device:
                    raise RuntimeError("Device fallback")
                if candidates:
                    vector = descriptor(image, max(candidates, key=lambda d: iou(d.box, truth)).box)
                    if vector is not None:
                        views.append(vector)
            samples[name, side] = views
    return [
        dict(
            reference=a,
            query=b,
            scores=[min(1.0, float(x @ y)) for x, y in product(samples[a, 0], samples[b, 1])],
        )
        for g in groups
        for a, b in product(g, repeat=2)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    seqs, _ = sequences(args.data, FIT + EVAL)
    model = SSDLite(settings("local_4gb", device=args.device))
    write(
        args.output / "manifest.json",
        dict(
            environment=doctor(),
            device=args.device,
            inputs={n: s.digest for n, s in seqs.items()},
            fit=FIT,
            evaluation=EVAL,
            script=sha(Path(__file__)),
        ),
    )
    for split, groups in (("fit", FIT), ("evaluation", EVAL)):
        rows = pairs(model, seqs, groups, args.device)
        write(args.output / f"{split}.json", rows)
        print(split, len(rows), sum(bool(r["scores"]) for r in rows), flush=True)


if __name__ == "__main__":
    main()
