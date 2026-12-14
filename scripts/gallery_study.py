"""Controlled object returns after reopening a gallery with a simulated hour gap."""

import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import yaml
from study import sha, write

from perceptloop.core import settings
from perceptloop.datasets import davis
from perceptloop.episodes import Episodes
from perceptloop.inference import SSDLite, doctor
from perceptloop.memory import ObjectMemory
from perceptloop.tracking import Tracker, iou

GRID = (0.80, 0.84, 0.88, 0.92, 0.96)
CALIBRATION = [
    ("car-turn", "drift-turn"),
    ("dog-agility", "dog-gooses"),
    ("motorbike", "scooter-gray"),
    ("mallard-water", "flamingo"),
]
TEST = [
    ("car-roundabout", "car-shadow"),
    ("dog", "libby"),
    ("bmx-bumps", "bike-packing"),
    ("mbike-trick", "scooter-black", "motocross-jump"),
    ("blackswan", "mallard-fly"),
    ("cows",),
    ("drift-chicane",),
    ("drift-straight",),
    ("cat-girl",),
    ("horsejump-high",),
]


def targets(groups):
    return [name for group in groups for name in group]


def window(seq, side, extended=False):
    if extended and side == 0:
        return range(0, min(30, len(seq.paths) // 2))
    start = int(len(seq.paths) * (0.25 + 0.5 * side))
    return range(start, start + 6)


def measure(
    seq,
    uid,
    side,
    store,
    cfg,
    detections,
    extended,
    counters=None,
    audit=None,
    supplement_factory=None,
):
    tracker = Tracker()
    memory = ObjectMemory(store, cfg)
    supplement = supplement_factory() if supplement_factory else None
    hits = []
    for j, i in enumerate(window(seq, side, extended)):
        t = j / seq.fps
        image = cv2.imread(str(seq.paths[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        dets = detections[seq.name, i]
        if supplement:
            dets = supplement(image, t, tracker, memory, dets, seq.name, i)
        tracks = tracker.update(t, dets)
        with patch("perceptloop.memory.time", return_value=1700000000 + side * 3600 + t):
            memory.update(t, image, tracks, True, detections=dets)
        if audit is not None:
            audit(seq.truth[i].get(uid), seq.label, dets, tracks, memory.links)
        if uid in seq.truth[i]:
            matches = [
                (iou(s.measurement, seq.truth[i][uid]), memory.links[s.id])
                for s in tracks
                if s.label == seq.label and s.measurement and s.id in memory.links
            ]
            if matches and max(matches)[0] >= 0.5:
                hits.append(max(matches)[1])
    if counters is not None:
        counters.update(memory.events)
    return hits[0 if side else -1] if hits else None


def panel(
    groups,
    mode,
    size,
    threshold,
    seqs,
    ids,
    detections,
    folder,
    extended,
    counters=None,
    *,
    match_calibration=None,
    audit=None,
    supplement_factory=None,
):
    cfg = settings(
        "local_4gb",
        appearance=mode,
        match_calibration=match_calibration,
        long_reid_hours=2,
        gallery_size=size,
        gallery_threshold=threshold,
    )
    pairs = []
    samples = storage = 0
    with TemporaryDirectory(dir=folder) as temp:
        for group in groups:
            for a in group:
                path = Path(temp) / f"{a}.sqlite"
                with closing(Episodes(path, create=True)) as db:
                    reference = measure(
                        seqs[a],
                        ids.get(a, [1])[0],
                        0,
                        db,
                        cfg,
                        detections,
                        extended,
                        counters,
                        audit(a, 0) if audit else None,
                        supplement_factory,
                    )
                    if mode == "adaptive":
                        count, n = db.db.execute(
                            "SELECT COUNT(*),COALESCE(SUM(length(vector)),0) FROM deep_anchors"
                        ).fetchone()
                        samples += count
                        storage += n
                    if size:
                        count, n = db.db.execute(
                            "SELECT COUNT(*),COALESCE(SUM(length(descriptor)),0) FROM appearance_samples"
                        ).fetchone()
                        samples += count
                        storage += n
                # Every query sees a fresh copy of the exact same persisted reference.
                with closing(Episodes(path, readonly=True)) as saved:
                    for b in group:
                        with closing(Episodes(None, create=True)) as query:
                            saved.db.backup(query.db)
                            result = measure(
                                seqs[b],
                                ids.get(b, [1])[0],
                                1,
                                query,
                                cfg,
                                detections,
                                extended,
                                counters,
                                audit(b, 1) if audit else None,
                                supplement_factory,
                            )
                        covered = reference is not None and result is not None
                        pairs.append(
                            dict(
                                reference=a,
                                query=b,
                                positive=a == b,
                                covered=covered,
                                reference_found=reference is not None,
                                query_found=result is not None,
                                linked=covered and result == reference,
                            )
                        )
    return dict(
        threshold=threshold,
        size=size,
        prototypes=samples,
        extra_bytes=storage,
        trials=pairs,
        positives=len(targets(groups)),
        negatives=len(pairs) - len(targets(groups)),
        positive_coverage=sum(x["positive"] and x["covered"] for x in pairs),
        negative_coverage=sum(not x["positive"] and x["covered"] for x in pairs),
        correct=sum(x["linked"] and x["positive"] for x in pairs),
        false_merges=sum(x["linked"] and not x["positive"] for x in pairs),
    )


def choose(results):
    return min(results, key=lambda r: (r["false_merges"], -r["correct"], -r["threshold"]))[
        "threshold"
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument(
        "--extended",
        action="store_true",
        help="Use longer test enrollment with unchanged short-window calibration",
    )
    args = p.parse_args()
    root = args.output
    root.mkdir(parents=True)
    names = targets(CALIBRATION + TEST)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate sequence")
    labels = {}
    ids = {}
    for config in ("davis", "value", "robust"):
        spec = yaml.safe_load(Path(f"configs/experiments/{config}.yaml").read_text())
        for split in ("train", "val", "holdout"):
            labels.update(spec.get(split, {}))
        ids.update(spec.get("ids", {}))
    seqs = {n: davis(args.data, n, labels[n], fps=24, ids=(ids.get(n, [1])[0],)) for n in names}
    if len({s.digest for s in seqs.values()}) != len(names) or any(
        len({labels[n] for n in group}) != 1 for group in CALIBRATION + TEST
    ):
        raise ValueError("Invalid probe groups")
    model = SSDLite(settings("local_4gb", device=args.device, appearance="hybrid"))
    write(
        root / "manifest.json",
        dict(
            environment=doctor(),
            inputs={n: s.digest for n, s in seqs.items()},
            calibration=CALIBRATION,
            test=TEST,
            grid=GRID,
            extended=args.extended,
            files={str(f): sha(f) for f in [Path(__file__), *Path("src/perceptloop").glob("*.py")]},
        ),
    )
    detections = {}
    thresholds = {}
    for split, groups in (("calibration", CALIBRATION), ("test", TEST)):
        extended = args.extended and split == "test"
        for name in targets(groups):
            seq = seqs[name]
            for side in (0, 1):
                for i in window(seq, side, extended):
                    detections[name, i] = model.predict(
                        cv2.imread(
                            str(seq.paths[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
                        )
                    )
            if model.device != args.device:
                raise RuntimeError("Device fallback")
        results = {}
        for mode in ("color", "hybrid"):

            def run(size, threshold, mode=mode, groups=groups, extended=extended):
                return panel(groups, mode, size, threshold, seqs, ids, detections, root, extended)

            if split == "calibration":
                results[mode] = [run(4, v) for v in GRID]
                thresholds[mode] = choose(results[mode])
                print(mode, thresholds[mode], flush=True)
            else:
                results[mode] = {
                    k: run(size, threshold)
                    for k, size, threshold in (
                        ("original", 0, 0.96),
                        ("one", 1, thresholds[mode]),
                        ("four", 4, thresholds[mode]),
                    )
                }
                for key, r in results[mode].items():
                    print(mode, key, {k: v for k, v in r.items() if k != "trials"}, flush=True)
        write(root / f"{split}.json", results)
        if split == "calibration":
            write(root / "thresholds.json", thresholds)


if __name__ == "__main__":
    main()
