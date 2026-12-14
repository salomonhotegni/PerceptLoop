"""Isolate descriptor matching from detector and track coverage."""

import argparse
import gc
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml
from gallery_study import CALIBRATION, TEST, targets, window
from study import sha, write

from perceptloop.core import settings
from perceptloop.datasets import davis
from perceptloop.embeddings import DIMENSIONS, CropEncoder, normalize
from perceptloop.inference import SSDLite, doctor, pool_feature
from perceptloop.memory import EXCLUDED, descriptor
from perceptloop.tracking import Tracker, iou

VARIANTS = ("dark", "scale", "perspective")
MODES = ("color", "ssdlite", "hybrid", *DIMENSIONS)


def alter(image, box, kind):
    x, y, r, b = box
    w, h = r - x, b - y
    if kind == "dark":
        return cv2.convertScaleAbs(image, alpha=0.55), box
    if kind == "scale":
        matrix = cv2.getRotationMatrix2D(((x + r) / 2, (y + b) / 2), 0, 0.55)
        changed = cv2.warpAffine(image, matrix, image.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
        return changed, (
            round(x + 0.225 * w),
            round(y + 0.225 * h),
            round(r - 0.225 * w),
            round(b - 0.225 * h),
        )
    if kind != "perspective":
        raise ValueError("Unknown transformation")
    # Trapezoidal warp about the target. An approximation to a viewpoint change.
    source = np.float32([[x, y], [r, y], [r, b], [x, b]])
    dest = np.float32([[x, y + 0.16 * h], [r, y], [r, b], [x, b - 0.16 * h]])
    changed = image.copy()
    matrix = cv2.getPerspectiveTransform(source, dest)
    patch = cv2.warpPerspective(image, matrix, image.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
    changed[y:b, x:r] = patch[y:b, x:r]
    return changed, box


def image_at(seq, i):
    image = cv2.imread(str(seq.paths[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Unreadable frame")
    return image


def select(seq, uid, side, model):
    tracker = Tracker()
    visible = []
    found = False
    hits = []
    for i in window(seq, side):
        image = image_at(seq, i)
        dets = model.predict(image)
        tracks = tracker.update(i / seq.fps, dets)
        truth = seq.truth[i].get(uid)
        if not truth:
            continue
        visible.append((i, truth))
        if any(d.label == seq.label and iou(truth, d.box) >= 0.5 for d in dets):
            found = True
        matches = [
            (iou(truth, t.measurement), t.measurement)
            for t in tracks
            if t.label == seq.label and t.confirmed and t.observed and t.measurement
        ]
        if matches and max(matches)[0] >= 0.5:
            hits.append((i, max(matches)[1]))
    idx = 0 if side else -1
    reason = "confirmed" if hits else "unconfirmed" if found else "missed" if visible else "absent"
    return visible[idx] if visible else None, hits[idx] if hits else None, reason


def inputs(seq, selection):
    for key, item in selection.items():
        if item is None:
            continue
        i, box = item
        image = image_at(seq, i)
        yield key, image, box
        if key == "reference":
            for kind in VARIANTS:
                changed, region = alter(image, box, kind)
                yield kind, changed, region


def detector_features(model, image, box):
    maps = []
    hook = model.model.backbone.register_forward_hook(
        lambda m, x, out: maps.append(next(iter(out.values()))[0].detach())
    )
    try:
        model.predict(image)
    finally:
        hook.remove()
    blob = pool_feature(maps[0].float().cpu().numpy(), box, image.shape[:2])
    return np.frombuffer(blob, dtype="<f4") if blob else None


def profile(costs, torch, device):
    return dict(
        count=len(costs),
        median_ms=float(np.median(costs)),
        p95_ms=float(np.percentile(costs, 95)),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
    )


def extract(seqs, ids, device):
    import torch

    vectors = {mode: {} for mode in MODES}
    profiles = {}
    picks = {}
    diagnostics = {}
    hashes = {}
    model = SSDLite(settings("local_4gb", device=device))
    if model.device != device:
        raise RuntimeError("Device fallback")
    hashes["ssdlite"] = sha(
        Path(torch.hub.get_dir())
        / "checkpoints"
        / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
    )
    costs = []
    color_costs = []
    for name, seq in seqs.items():
        if seq.label.casefold().strip() in EXCLUDED:
            raise ValueError("Ineligible target")
        picks[name] = {}
        diagnostics[name] = {}
        for side, key in enumerate(("reference", "query")):
            truth, observed, status = select(seq, ids.get(name, [1])[0], side, model)
            picks[name][key] = truth
            picks[name]["detected_" + key] = observed
            diagnostics[name][key] = status
        for key, image, box in inputs(seq, picks[name]):
            start = perf_counter()
            c = descriptor(image, box)
            color_costs.append(1000 * (perf_counter() - start))
            start = perf_counter()
            v = detector_features(model, image, box)
            costs.append(1000 * (perf_counter() - start))
            vectors["color"][name, key] = c
            vectors["ssdlite"][name, key] = v
            vectors["hybrid"][name, key] = (
                normalize(np.concatenate((c * 0.35**0.5, v * 0.65**0.5)))
                if c is not None and v is not None
                else None
            )
        if model.device != device:
            raise RuntimeError("Device fallback")
    profiles["ssdlite"] = profile(costs, torch, device)
    profiles["color"] = profile(color_costs, torch, "cpu")
    print("SSDLite complete", flush=True)
    del model
    for mode in DIMENSIONS:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        encoder = CropEncoder(mode, device)
        hashes[mode] = sha(encoder.checkpoint)
        for _ in range(5):
            encoder.encode(np.zeros((224, 224, 3), np.uint8), (0, 0, 224, 224), "cup")
        costs = []
        for name, seq in seqs.items():
            for key, image, box in inputs(seq, picks[name]):
                start = perf_counter()
                vectors[mode][name, key] = encoder.encode(image, box, seq.label)
                costs.append(1000 * (perf_counter() - start))
        profiles[mode] = profile(costs, torch, device)
        print(mode, profiles[mode], flush=True)
        del encoder
    return vectors, diagnostics, profiles, hashes


def pairs(groups, vectors, kind):
    trials = []
    ref = "detected_reference" if kind == "detected" else "reference"
    query = "detected_query" if kind == "detected" else kind
    for group in groups:
        for a in group:
            for b in group:
                x, y = vectors.get((a, ref)), vectors.get((b, query))
                score = None if x is None or y is None else float(np.clip(x @ y, -1.0, 1.0))
                trials.append(dict(a=a, b=b, positive=a == b, score=score))
    return trials


def metrics(trials, threshold):
    positives = [r for r in trials if r["positive"]]
    negatives = [r for r in trials if not r["positive"]]

    def available(rows):
        return [r["score"] for r in rows if r["score"] is not None]

    pos, neg = available(positives), available(negatives)
    return dict(
        correct=sum(x >= threshold for x in pos),
        false_merges=sum(x >= threshold for x in neg),
        covered_positive=len(pos),
        covered_negative=len(neg),
        positives=len(positives),
        negatives=len(negatives),
        below_threshold=sum(x < threshold for x in pos),
        auc=float(np.mean([float(x > y) + 0.5 * (x == y) for x in pos for y in neg]))
        if pos and neg
        else None,
    )


def calibrate(trials):
    grid = [(metrics(trials, i / 100), i / 100) for i in range(101)]
    if not grid[0][0]["covered_negative"] or not grid[0][0]["covered_positive"]:
        raise ValueError("Need positive and negative calibration pairs")
    return min(grid, key=lambda item: (item[0]["false_merges"], -item[0]["correct"], -item[1]))[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True)
    names = targets(CALIBRATION + TEST)
    labels = {}
    ids = {}
    for config in ("davis", "value", "robust"):
        spec = yaml.safe_load(Path(f"configs/experiments/{config}.yaml").read_text())
        for split in ("train", "val", "holdout"):
            labels.update(spec.get(split, {}))
        ids.update(spec.get("ids", {}))
    seqs = {n: davis(args.data, n, labels[n], fps=24, ids=(ids.get(n, [1])[0],)) for n in names}
    if len({s.digest for s in seqs.values()}) != len(names) or any(
        len({labels[n] for n in g}) != 1 for g in CALIBRATION + TEST
    ):
        raise ValueError("Invalid probe groups")
    vectors, diagnostics, profiles, hashes = extract(seqs, ids, args.device)
    write(
        root / "manifest.json",
        dict(
            environment=doctor(),
            device=args.device,
            inputs={n: s.digest for n, s in seqs.items()},
            weights=hashes,
            files={
                str(f): sha(f)
                for f in [
                    Path(__file__),
                    Path("scripts/gallery_study.py"),
                    *Path("src/perceptloop").glob("*.py"),
                ]
            },
            calibration=CALIBRATION,
            test=TEST,
        ),
    )
    write(root / "coverage.json", diagnostics)
    write(root / "profiles.json", profiles)
    thresholds = {m: calibrate(pairs(CALIBRATION, v, "query")) for m, v in vectors.items()}
    write(root / "thresholds.json", thresholds)
    results = {}
    for mode, v in vectors.items():
        results[mode] = {}
        for kind in ("query", "detected", *VARIANTS):
            rows = pairs(TEST, v, kind)
            results[mode][kind] = dict(**metrics(rows, thresholds[mode]), trials=rows)
        print(
            mode,
            thresholds[mode],
            [(k, r["correct"], r["false_merges"]) for k, r in results[mode].items()],
        )
    write(root / "results.json", results)


if __name__ == "__main__":
    main()
