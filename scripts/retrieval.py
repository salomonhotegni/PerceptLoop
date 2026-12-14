"""Controlled gaps between two windows with independent scoring from mask boxes."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import cv2

from perceptloop.core import settings
from perceptloop.datasets import Sequence, davis
from perceptloop.episodes import Episodes
from perceptloop.inference import SSDLite
from perceptloop.memory import ObjectMemory
from perceptloop.tracking import Tracker, iou


def probe(model: SSDLite, a: Sequence, b: Sequence, mode: str, *, long_gap: bool = False) -> dict:
    cfg = settings("local_4gb", appearance=mode, long_reid_hours=2 if long_gap else 0)
    tracker = Tracker()
    ids = []
    delays = []
    with closing(Episodes(None, create=True)) as store:
        memory = ObjectMemory(store, cfg)
        for k, seq in enumerate((a, b)):
            start = int(len(seq.paths) * (0.25 + 0.5 * k))
            hits = []
            for j in range(6):
                i = start + j
                t = k * (3600 if long_gap else 3) + j / seq.fps
                image = cv2.imread(
                    str(seq.paths[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
                )
                dets = model.predict(image)
                tracks = tracker.update(t, dets)
                memory.update(t, image, tracks, True, detections=dets)
                # Target identity is used only for scoring after memory association.
                if 1 in seq.truth[i]:
                    candidates = [
                        (iou(s.measurement, seq.truth[i][1]), memory.links[s.id])
                        for s in tracks
                        if s.label == seq.label and s.measurement and s.id in memory.links
                    ]
                    if candidates and max(candidates)[0] >= 0.5:
                        hits.append((j, max(candidates)[1]))
            ids.append(hits[0 if k else -1][1] if hits else None)
            delays.append(hits[0][0] if hits else None)
    return dict(
        reference=a.name,
        query=b.name,
        positive=a.name == b.name,
        covered=None not in ids,
        linked=None not in ids and ids[0] == ids[1],
        query_delay_frames=delays[1],
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    p.add_argument("--long-gap", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    manifest = json.loads((args.study / "manifest.json").read_text())
    spec = manifest["spec"]
    seqs = {
        name: davis(args.data, name, label, fps=spec["fps"]) for name, label in spec["val"].items()
    }
    if any(s.digest != manifest["inputs"][n] or len(s.paths) < 24 for n, s in seqs.items()):
        raise ValueError("Mismatched or short sequence")
    pairs = [(n, n) for n in seqs]
    for a, b in (("car-roundabout", "car-shadow"), ("dog", "libby")):
        if a in seqs and b in seqs:
            pairs.extend([(a, b), (b, a)])
    device = manifest["candidates"]["grid-0"]["device"]
    model = SSDLite(settings("local_4gb", device=device, appearance="hybrid"))
    results = {}
    for mode in ("color", "hybrid"):
        trials = [probe(model, seqs[a], seqs[b], mode, long_gap=args.long_gap) for a, b in pairs]
        if model.device != device:
            raise RuntimeError("Device fallback")
        tp = sum(x["linked"] and x["positive"] for x in trials)
        fp = sum(x["linked"] and not x["positive"] for x in trials)
        results[mode] = dict(
            gap_seconds=3600 if args.long_gap else 3,
            trials=trials,
            correct=tp,
            false_merges=fp,
            coverage=sum(x["covered"] for x in trials),
            recall=tp / len(seqs),
            precision=tp / (tp + fp) if tp + fp else None,
        )
    with (
        args.output or args.study / ("long_retrieval.json" if args.long_gap else "retrieval.json")
    ).open("x") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
