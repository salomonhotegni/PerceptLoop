"""TrackEval adapter for single-class, fully annotated, contiguous JSONL sequences."""

import argparse
import json
from pathlib import Path

import numpy as np
from trackeval.metrics import CLEAR, HOTA, Identity


def load(path: Path) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    ids = {}
    frames = []
    boxes = []
    with path.open() as f:
        for index, line in enumerate(f):
            row = json.loads(line)
            if row["frame"] != index:
                raise ValueError(f"{path} requires consecutive frames starting at zero")
            tracks = row["tracks"]
            frame = np.array([ids.setdefault(t["id"], len(ids)) for t in tracks], dtype=int)
            bb = np.array([t["box"] for t in tracks], dtype=float).reshape(-1, 4)
            if (
                len(set(frame)) != len(frame)
                or not np.isfinite(bb).all()
                or np.any(bb[:, 2:] <= bb[:, :2])
            ):
                raise ValueError(f"Invalid track in {path} frame {index}")
            frames.append(frame)
            boxes.append(bb)
    return frames, boxes, len(ids)


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    delta = np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2])
    intersection = np.prod(np.maximum(0, delta), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return intersection / (area_a[:, None] + area_b - intersection)


def metric_inputs(truth: Path, trace: Path) -> dict:
    gt, boxes, n = load(truth)
    pred, results, m = load(trace)
    if not gt or len(gt) != len(pred):
        raise ValueError("Ground truth and output must cover the same nonempty sequence")
    return dict(
        num_timesteps=len(gt),
        num_gt_ids=n,
        num_tracker_ids=m,
        gt_ids=gt,
        tracker_ids=pred,
        num_gt_dets=sum(map(len, gt)),
        num_tracker_dets=sum(map(len, pred)),
        similarity_scores=[overlap(a, b) for a, b in zip(boxes, results, strict=True)],
    )


def evaluate(truth: Path, trace: Path, *, counts: bool = False) -> dict[str, float]:
    data = metric_inputs(truth, trace)
    cfg = {"PRINT_CONFIG": False, "THRESHOLD": 0.5}
    clear = CLEAR(cfg).eval_sequence(data)
    result = dict(
        HOTA=float(np.mean(HOTA().eval_sequence(data)["HOTA"])),
        IDF1=float(Identity(cfg).eval_sequence(data)["IDF1"]),
        IDSW=int(clear["IDSW"]),
    )
    if counts:
        result.update(CLR_TP=int(clear["CLR_TP"]), CLR_FP=int(clear["CLR_FP"]))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--batch", action="store_true")
    p.add_argument("--counts", action="store_true", help="Include CLEAR match and unmatched counts")
    args = p.parse_args()
    folder = args.directory
    if args.batch:
        batch = {}
        for d in sorted(folder.iterdir()):
            if d.is_dir():
                score = d / "score"
                batch[d.name] = {
                    f.stem: evaluate(score / "truth.jsonl", f, counts=args.counts)
                    for f in sorted(score.glob("*.jsonl"))
                    if f.name != "truth.jsonl"
                }
        print(json.dumps(batch))
        raise SystemExit(0)
    truth = folder / "truth.jsonl"
    print(
        json.dumps(
            {
                f.stem: evaluate(truth, f, counts=args.counts)
                for f in sorted(folder.glob("*.jsonl"))
                if f != truth
            },
            indent=2,
        )
    )
