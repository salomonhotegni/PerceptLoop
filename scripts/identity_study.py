"""Replay locked crop windows with two enrollment rules and audit covered returns."""

import argparse
import json
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from calibration_data import EVAL, sequences
from gallery_study import window
from study import sha, write
from train_crops import HOLDOUT

from perceptloop.core import settings
from perceptloop.episodes import Episodes
from perceptloop.inference import SSDLite, doctor, supplement
from perceptloop.memory import ObjectMemory, descriptor
from perceptloop.tracking import Tracker, iou


def diagnose(info):
    if not info["covered"]:
        return "uncovered"
    if info["linked"]:
        return "history return" if info["history"] else "existing match"
    if not info["positive"]:
        return "separate"
    if info["hits"] < 3:
        return "short enrollment"
    if info["query_confidence"] < 0.75:
        return "weak query"
    if info["reference_confidence"] < 0.75 or info["similarity"] is None:
        return "weak final reference"
    if info["decision"] in ("low_confidence", "unsupported"):
        return "calibration veto"
    if info["runner"] is not None and info["similarity"] - info["runner"] < 0.12:
        return "competing identity"
    if info["similarity"] < 0.96:
        return "appearance change"
    return "other rejection"


def observe(seq, uid, side, frames, cache, db, cfg, counts):
    tr = Tracker()
    memory = ObjectMemory(db, cfg)
    target = None
    for j, item in enumerate(frames):
        i = item["frame"]
        image = cv2.imread(str(seq.paths[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        ds = cache[seq.name, i, tuple(item["box"] or ())]
        t = j / seq.fps
        tracks = tr.update(t, ds)
        with patch("perceptloop.memory.time", return_value=1700000000 + side * 3600 + t):
            memory.update(t, image, tracks, True, detections=ds)
        if uid not in seq.truth[i] or (side and target is not None):
            continue
        hits = [
            (iou(s.measurement, seq.truth[i][uid]), memory.links[s.id], s.id, s)
            for s in tracks
            if s.label == seq.label and s.measurement and s.id in memory.links
        ]
        if hits and max(hits)[0] >= 0.5:
            _, oid, tid, s = max(hits)
            event = next(
                (e for e in memory.last_events if e["track_id"] == tid and e["object_id"] == oid),
                {},
            )
            target = (oid, s.last_confidence, descriptor(image, s.measurement), event)
    counts.update(memory.events)
    return target


def check_window(seq, side, frames):
    if [(r["name"], r["frame"]) for r in frames] != [
        (seq.name, i) for i in window(seq, side, True)
    ]:
        raise ValueError("Unexpected replay window")


def evaluate(root, groups, prior, seqs, ids, cache, cfg):
    windows = iter(prior["windows"])
    results = []
    counts = Counter()
    views = 0
    with TemporaryDirectory(dir=root) as temp:
        for group in groups:
            for a in group:
                path = Path(temp) / f"{a}.sqlite"
                frames = next(windows)
                check_window(seqs[a], 0, frames)
                with closing(Episodes(path, create=True)) as db:
                    ref = observe(seqs[a], ids.get(a, [1])[0], 0, frames, cache, db, cfg, counts)
                    if cfg.robust_memory:
                        views += db.db.execute("SELECT COUNT(*) FROM identity_views").fetchone()[0]
                with closing(Episodes(path, readonly=True)) as saved:
                    refs = {
                        r["id"]: r
                        for r in saved.db.execute(
                            "SELECT * FROM objects WHERE label=?", (seqs[a].label,)
                        )
                    }
                    for b in group:
                        frames = next(windows)
                        check_window(seqs[b], 1, frames)
                        with closing(Episodes(None, create=True)) as query:
                            saved.db.backup(query.db)
                            q = observe(
                                seqs[b], ids.get(b, [1])[0], 1, frames, cache, query, cfg, counts
                            )
                        covered = ref is not None and q is not None
                        entry = dict(
                            reference=a,
                            query=b,
                            positive=a == b,
                            covered=covered,
                            reference_found=ref is not None,
                            query_found=q is not None,
                            linked=covered and ref[0] == q[0],
                        )
                        if not cfg.robust_memory and entry != prior["trials"][len(results)]:
                            raise ValueError(f"Baseline changed for {a} / {b}")
                        if covered:
                            row = refs[ref[0]]
                            scores = {
                                k: min(
                                    1.0, float(q[2] @ np.frombuffer(v["descriptor"], dtype="<f4"))
                                )
                                for k, v in refs.items()
                                if v["descriptor"] is not None and q[2] is not None
                            }
                            entry.update(
                                hits=row["hits"],
                                reference_confidence=row["confidence"],
                                query_confidence=q[1],
                                similarity=scores.get(ref[0]),
                                runner=max(
                                    (score for k, score in scores.items() if k != ref[0]),
                                    default=None,
                                ),
                                decision=q[3].get("match_decision"),
                                event=q[3].get("kind"),
                                selected=q[3].get("similarity"),
                                history="view_count" in q[3],
                                second=q[3].get("corroborating_similarity"),
                                views=q[3].get("view_count"),
                            )
                        entry["reason"] = diagnose(entry)
                        results.append(entry)
    if next(windows, None) is not None or len(results) != len(prior["trials"]):
        raise ValueError("Unexpected trial count")
    return dict(
        trials=results,
        events=dict(counts),
        views=views,
        positive_coverage=sum(t["positive"] and t["covered"] for t in results),
        negative_coverage=sum(not t["positive"] and t["covered"] for t in results),
        correct=sum(t["positive"] and t["linked"] for t in results),
        false_merges=sum(not t["positive"] and t["linked"] for t in results),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--verify-retrieval",
        type=Path,
        help="Compare accelerated and scalar histories with a frozen identity study",
    )
    parser.add_argument(
        "--compare-deferral",
        action="store_true",
        help="Verify the fast control then test delayed assignment",
    )
    parser.add_argument("--prior", type=Path, default=Path("runs/crops17"))
    parser.add_argument(
        "--calibration", type=Path, default=Path("runs/confidence14/calibration.json")
    )
    parser.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    args = parser.parse_args()
    if args.compare_deferral and not args.verify_retrieval:
        parser.error("--compare-deferral requires --verify-retrieval")
    root = args.root
    root.mkdir(parents=True)
    meta = json.loads((args.prior / "evaluation.json").read_text())
    device = json.loads((args.prior / "training.json").read_text())["device"]
    seqs, ids = sequences(args.data, EVAL + HOLDOUT)
    if meta["inputs"] != {n: s.digest for n, s in seqs.items()} or sha(args.calibration) != next(
        v for k, v in meta["files"].items() if k.endswith("calibration.json")
    ):
        raise ValueError("Source or calibration changed")
    files = [
        Path(__file__),
        Path("scripts/gallery_study.py"),
        Path("scripts/calibration_data.py"),
        Path("scripts/train_crops.py"),
        args.calibration,
        *args.prior.glob("*-heuristic.json"),
        *Path("src/perceptloop").glob("*.py"),
    ]
    write(
        root / "manifest.json",
        dict(environment=doctor(), inputs=meta["inputs"], files={str(f): sha(f) for f in files}),
    )
    if args.verify_retrieval:
        reference = json.loads((args.verify_retrieval / "manifest.json").read_text())
        if reference["inputs"] != meta["inputs"] or any(
            sha(p) != next(v for k, v in reference["files"].items() if k.endswith(p.name))
            for p in (
                args.calibration,
                args.prior / "panel-heuristic.json",
                args.prior / "holdout-heuristic.json",
            )
        ):
            raise ValueError("Frozen study inputs changed")
    model = SSDLite(settings("local_4gb", device=device, appearance="hybrid"))
    for split, groups in (("panel", EVAL), ("holdout", HOLDOUT)):
        prior = json.loads((args.prior / f"{split}-heuristic.json").read_text())
        primary, cache = {}, {}
        for frames in prior["windows"]:
            for item in frames:
                n, i = item["name"], item["frame"]
                box = tuple(item["box"] or ())
                if (n, i, box) in cache:
                    continue
                image = cv2.imread(
                    str(seqs[n].paths[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
                )
                if (n, i) not in primary:
                    primary[n, i] = model.predict(image)
                ds = primary[n, i]
                cache[n, i, box] = (
                    supplement(model, image, ds, box, require_interior=True) if box else ds
                )
                if model.device != device:
                    raise RuntimeError("Device fallback")
        print(split, len(primary), "frames", flush=True)
        modes = ("scalar", "fast") if args.verify_retrieval else ("baseline", "robust")
        if args.compare_deferral:
            modes = ("fast", "deferred")
        for mode in modes:
            cfg = settings(
                "local_4gb",
                appearance="adaptive",
                long_reid_hours=2,
                match_calibration=str(args.calibration),
                robust_memory=mode != "baseline",
                fast_retrieval=mode in ("fast", "deferred"),
                defer_identity=mode == "deferred",
            )
            result = evaluate(root, groups, prior, seqs, ids, cache, cfg)
            if args.verify_retrieval and mode != "deferred":
                frozen = json.loads((args.verify_retrieval / f"{split}-robust.json").read_text())
                if result != frozen:
                    raise RuntimeError(f"Retrieval mismatch in {split} / {mode}")
            write(root / f"{split}-{mode}.json", result)
            print(
                split,
                mode,
                {k: v for k, v in result.items() if k not in ("trials", "events")},
                Counter(t["reason"] for t in result["trials"] if t["positive"]),
                flush=True,
            )


if __name__ == "__main__":
    main()
