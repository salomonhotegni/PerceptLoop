"""Evaluate detection and tracking on the labelled KITTI tracking sequences.

`detect` runs a detector once per sequence at a low threshold and saves every detection. With
--labels it saves the labelled boxes instead, to score the tracker with a perfect detector.
`score` filters and tracks those detections with perceptloop-track, then scores them. For each
detector it chooses the threshold and output rule on TUNE and reports them on TEST, the train
and validation split of KITTI MOTS. Run `score` in the scripts/eval-requirements.txt environment.
"""

import argparse
import json
import os
import struct
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

FPS = 10
TUNE = [f"{i:04d}" for i in (0, 1, 3, 4, 5, 9, 11, 12, 15, 17, 19, 20)]
TEST = [f"{i:04d}" for i in (2, 6, 7, 8, 10, 13, 14, 16, 18)]
CLASSES = {"car": "Car", "person": "Pedestrian"}
# Look-alikes: KITTI counts a detection on one of these as neither right nor wrong.
NEIGHBORS = {"Car": "Van", "Pedestrian": "Person"}
# Minimum box height in pixels and maximum occlusion. Truncated objects are never required.
LEVELS = {"easy": (40, 0), "moderate": (25, 1), "hard": (25, 2)}
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
# all: everything the tracker returns, as in the PerceptLoop overlay. confirmed: at least two
# detections. current: confirmed and not missed by the latest detector call.
RULES = ("all", "confirmed", "current")


@dataclass(frozen=True)
class Config:
    confidence: float = 0.4
    rule: str = "all"
    interval: int = 1

    @property
    def name(self) -> str:
        return f"c{self.confidence:g}-{self.rule}-n{self.interval}"


@dataclass
class Truth:
    names: np.ndarray
    truncated: np.ndarray
    occluded: np.ndarray
    boxes: np.ndarray


def read_truth(path: Path, frames: int) -> list[Truth]:
    rows = defaultdict(list)
    for line in path.read_text().splitlines():
        p = line.split()
        rows[int(p[0])].append((p[2], int(p[3]), int(p[4]), [float(x) for x in p[6:10]]))
    if rows and max(rows) >= frames:
        raise ValueError(f"{path} has labels past the last image")
    result = []
    for i in range(frames):
        names, truncated, occluded, boxes = zip(*rows[i], strict=True) if rows[i] else [()] * 4
        result.append(
            Truth(
                np.array(names, dtype=str),
                np.array(truncated, dtype=int),
                np.array(occluded, dtype=int),
                np.array(boxes, dtype=float).reshape(-1, 4),
            )
        )
    return result


def read_detections(path: Path) -> list[list[tuple]]:
    """Box, score and label of every detection, by frame."""
    result: list[list[tuple]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("frame"):
            result.append([])
        else:
            p = line.split(" ", 6)
            result[-1].append((tuple(map(int, p[1:5])), float(p[5]), p[6]))
    return result


def areas(boxes: np.ndarray) -> np.ndarray:
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def overlaps(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IoU, and the share of each box in a that b covers."""
    size = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    shared = np.prod(np.maximum(size, 0), axis=2)
    own = areas(a)[:, None]
    union = own + areas(b)[None] - shared
    zero = np.zeros_like(shared)
    return (
        np.divide(shared, union, out=zero.copy(), where=union > 0),
        np.divide(shared, own, out=zero, where=own > 0),
    )


def assign(
    truth: Truth, boxes: np.ndarray, name: str, level: str, overlap: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match boxes, best score first, to one frame of labels.

    Returns 1 (right), 0 (wrong) or -1 (not counted) for each box, which labels must be found,
    and which of those were found.
    """
    height, occluded = LEVELS[level]
    tall = truth.boxes[:, 3] - truth.boxes[:, 1] >= height
    required = (truth.names == name) & tall
    required &= (truth.occluded <= occluded) & (truth.truncated == 0)
    optional = np.isin(truth.names, (name, NEIGHBORS[name])) & ~required
    iou, _ = overlaps(boxes, truth.boxes)
    _, inside = overlaps(boxes, truth.boxes[truth.names == "DontCare"])
    free = np.ones(len(truth.names), dtype=bool)
    status = np.zeros(len(boxes), dtype=int)
    for i, box in enumerate(boxes):
        for group, value in ((required, 1), (optional, -1)):
            score = np.where(group & free, iou[i], -1.0)
            if len(score) and score.max() >= overlap:
                free[score.argmax()] = False
                status[i] = value
                break
        else:
            if (inside[i] > 0.5).any() or box[3] - box[1] < height:
                status[i] = -1
    return status, required, required & ~free


def average_precision(status: np.ndarray, scores: np.ndarray, required: int, recalls) -> float:
    """Mean over the recalls of the best precision reached at that recall or a higher one."""
    if not required:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    status = status[order]
    right, wrong = np.cumsum(status == 1), np.cumsum(status == 0)
    precision = right / np.maximum(right + wrong, 1)
    best = np.append(np.maximum.accumulate(precision[::-1])[::-1], 0.0)
    return float(best[np.searchsorted(right / required, recalls, side="left")].mean())


def pick(found: list[tuple], label: str, confidence: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    rows = sorted(
        ((s, b) for b, s, n in found if n == label and s >= confidence), key=lambda r: -r[0]
    )
    return (
        np.array([b for _, b in rows], dtype=float).reshape(-1, 4),
        np.array([s for s, _ in rows], dtype=float),
    )


def detection_ap(truth: list[Truth], found: list[list[tuple]]) -> dict:
    recalls = np.arange(1, 41) / 40
    result: dict = {}
    for label, name in CLASSES.items():
        picked = [pick(f, label) for f in found]
        for overlap in (0.5, 0.7) if name == "Car" else (0.5,):
            row = result.setdefault(name, {}).setdefault(f"iou_{overlap}", {})
            for level in LEVELS:
                matched = [
                    assign(t, b, name, level, overlap)
                    for t, (b, _) in zip(truth, picked, strict=True)
                ]
                status = np.concatenate([m[0] for m in matched])
                scores = np.concatenate([s for _, s in picked])
                required = sum(int(m[1].sum()) for m in matched)
                row[level] = average_precision(status, scores, required, recalls)
    return result


def error_profile(truth: list[Truth], found: list[list[tuple]], confidence: float) -> dict:
    """Recall by object height, and what the false positives cover, at one threshold."""
    result = {}
    bins = ((25, 40), (40, 80), (80, 10_000))
    for label, name in CLASSES.items():
        total, hit, right, wrong = defaultdict(int), defaultdict(int), 0, 0
        covers: dict[str, int] = defaultdict(int)
        for t, f in zip(truth, found, strict=True):
            boxes, _ = pick(f, label, confidence)
            status, required, matched = assign(t, boxes, name, "hard", 0.5)
            height = t.boxes[:, 3] - t.boxes[:, 1]
            for low, high in bins:
                chosen = required & (height >= low) & (height < high)
                key = f"{low}-{high}" if high < 10_000 else f"{low}+"
                total[key] += int(chosen.sum())
                hit[key] += int((chosen & matched).sum())
            right += int((status == 1).sum())
            wrong += int((status == 0).sum())
            _, inside = overlaps(boxes[status == 0], t.boxes)
            for row in inside:
                if len(row) and row.max() >= 0.5:
                    covers[str(t.names[row.argmax()])] += 1
                else:
                    covers["nothing labelled"] += 1
        result[name] = {
            "right": right,
            "wrong": wrong,
            "objects_by_height": dict(total),
            "recall_by_height": {k: hit[k] / n for k, n in total.items() if n},
            "wrong_mostly_inside": dict(sorted(covers.items(), key=lambda kv: -kv[1])),
        }
    return result


def image_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG file")
    return struct.unpack(">II", head[16:24])


def stream(found: list[list[tuple]], config: Config) -> str:
    """Input for perceptloop-track. A skipped frame advances predictions only."""
    lines = []
    for i, detections in enumerate(found):
        use = i % config.interval == 0
        lines.append(f"frame {i / FPS!r} {'detect' if use else 'predict'}")
        for box, score, label in detections if use else ():
            if score >= config.confidence:
                lines.append(f"det {' '.join(map(str, box))} {score!r} {label}")
    return "\n".join(lines) + "\n"


def kitti_rows(tracks: str, rule: str, width: int, height: int) -> str:
    """perceptloop-track output as KITTI result lines, with boxes clipped to the image."""
    lines = []
    for line in tracks.splitlines():
        p = line.split(" ", 12)
        confirmed, misses, name = p[8] == "1", int(p[9]), CLASSES.get(p[12])
        if name is None or (rule != "all" and not confirmed) or (rule == "current" and misses):
            continue
        left, top, right, bottom = map(int, p[2:6])
        left, right = max(left, 0), min(right, width)
        top, bottom = max(top, 0), min(bottom, height)
        if right > left and bottom > top:
            box = f"{left} {top} {right} {bottom}"
            lines.append(
                f"{p[0]} {p[1]} {name} -1 -1 -10 {box} -1 -1 -1 -1000 -1000 -1000 -10 {p[6]}"
            )
    return "".join(line + "\n" for line in lines)


class Scorer:
    """TrackEval's KITTI rules and metrics over folders of KITTI result files."""

    def __init__(self, data: Path, work: Path, lengths: dict[str, int]) -> None:
        self.truth, self.trackers = work / "truth", work / "tracks"
        self.truth.mkdir(parents=True, exist_ok=True)
        link = self.truth / "label_02"
        if not link.exists():
            link.symlink_to((data / "training/label_02").resolve())
        for seq, n in lengths.items():
            row = f"{seq} empty 000000 {n:06d}\n"
            (self.truth / f"evaluate_tracking.seqmap.{seq}").write_text(row)

    def sequence(self, tracker: str, seq: str) -> dict:
        from trackeval.datasets import Kitti2DBox
        from trackeval.metrics import CLEAR, HOTA, Identity

        dataset = Kitti2DBox(
            {
                "GT_FOLDER": str(self.truth),
                "TRACKERS_FOLDER": str(self.trackers),
                "TRACKERS_TO_EVAL": [tracker],
                "SPLIT_TO_EVAL": seq,
                "PRINT_CONFIG": False,
            }
        )
        quiet = {"PRINT_CONFIG": False}
        raw = dataset.get_raw_seq_data(tracker, seq)
        result = {}
        for name in ("car", "pedestrian"):
            data = dataset.get_preprocessed_seq_data(raw, name)
            result[name] = [m.eval_sequence(data) for m in (HOTA(), CLEAR(quiet), Identity(quiet))]
        return result

    @staticmethod
    def combine(sequences: dict[str, dict]) -> dict:
        from trackeval.metrics import CLEAR, HOTA, Identity

        quiet = {"PRINT_CONFIG": False}
        result = {}
        for name in ("car", "pedestrian"):
            hota, clear, identity = (
                m.combine_sequences({s: r[name][k] for s, r in sequences.items()})
                for k, m in enumerate((HOTA(), CLEAR(quiet), Identity(quiet)))
            )
            row = {k: 100 * float(np.mean(hota[k])) for k in ("HOTA", "DetA", "AssA")}
            row |= {"MOTA": 100 * float(clear["MOTA"]), "IDF1": 100 * float(identity["IDF1"])}
            row |= {
                "recall": 100 * float(clear["CLR_Re"]),
                "precision": 100 * float(clear["CLR_Pr"]),
            }
            row |= {k: int(clear[k]) for k in ("IDSW", "Frag", "MT", "PT", "ML")}
            row |= {"objects": int(clear["CLR_TP"] + clear["CLR_FN"])}
            result[name] = row
        result["mean_HOTA"] = (result["car"]["HOTA"] + result["pedestrian"]["HOTA"]) / 2
        return result


def label_detections(truth: list[Truth]) -> list[list[tuple]]:
    """The labelled cars and pedestrians as a perfect detector would report them."""
    labels = {name: label for label, name in CLASSES.items()}
    return [
        [
            (tuple(round(x) for x in box), 1.0, labels[name])
            for name, box in zip(t.names, t.boxes.tolist(), strict=True)
            if name in labels
        ]
        for t in truth
    ]


def detect(args: argparse.Namespace) -> None:
    out = args.output / args.name / "detections"
    out.mkdir(parents=True, exist_ok=True)
    sequences = {"tune": TUNE, "test": TEST, "all": sorted(TUNE + TEST)}[args.split]
    if done := [s for s in sequences if (out / f"{s}.txt").exists()]:
        raise SystemExit(f"{out} already has {', '.join(done)}")
    if args.labels:
        for seq in sequences:
            frames = len(list((args.data / "training/image_02" / seq).glob("*.png")))
            found = label_detections(read_truth(args.data / f"training/label_02/{seq}.txt", frames))
            (out / f"{seq}.txt").write_text(stream(found, Config()))
        return

    def run(seq: str) -> None:
        source = args.data / "training/image_02" / seq
        if args.torch_python:
            script = Path(__file__).with_name("detector_benchmark.py")
            command = [str(args.torch_python), str(script), str(args.runner), str(args.model)]
            command += [str(source), "--worker", "torch"]
        else:
            command = [str(args.runner), "--model", str(args.model), "--source", str(source)]
        command += ["--device", args.device, "--confidence", str(args.confidence)]
        command += ["--threads", "4", "--detections", str(out / f"{seq}.txt")]
        command += ["--tiles", args.tiles] if args.tiles else []
        command += ["--input", args.input] if args.input else []
        command += ["--precision", args.precision] if args.precision else []
        command += ["--engine-cache", str(args.engine_cache)] if args.engine_cache else []
        subprocess.run(command, stdout=subprocess.DEVNULL, check=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, sequences))


def _track(job: tuple) -> None:
    binary, detections, out, config, size = job
    run = subprocess.run(
        [str(binary)],
        input=stream(read_detections(detections), config),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(kitti_rows(run.stdout, config.rule, *size))


def _score(job: tuple) -> dict:
    scorer, tracker, seq = job
    return scorer.sequence(tracker, seq)


def _detections(job: tuple) -> dict:
    data, folder, sequences, lengths, thresholds = job
    truth, found = [], []
    for seq in sequences:
        truth += read_truth(data / f"training/label_02/{seq}.txt", lengths[seq])
        found += read_detections(folder / f"{seq}.txt")
    return {
        "AP": detection_ap(truth, found),
        "at_threshold": {f"{c:g}": error_profile(truth, found, c) for c in thresholds},
    }


def score(args: argparse.Namespace) -> None:
    images = {s: sorted((args.data / "training/image_02" / s).glob("*.png")) for s in TUNE + TEST}
    lengths = {s: len(files) for s, files in images.items()}
    sizes = {s: image_size(files[0]) for s, files in images.items()}
    report = {"tune": TUNE, "test": TEST, "frames": lengths, "arms": {}}
    with ProcessPoolExecutor(args.jobs) as pool:

        def evaluate(arm: str, configs: list[Config], sequences: list[str]) -> dict[Config, dict]:
            work = args.output / arm
            scorer = Scorer(args.data, work, lengths)
            pairs = list(product(configs, sequences))
            tracks = [
                (
                    args.tracker,
                    work / f"detections/{s}.txt",
                    work / f"tracks/{c.name}/data/{s}.txt",
                    c,
                    sizes[s],
                )
                for c, s in pairs
            ]
            list(pool.map(_track, tracks))
            results = pool.map(_score, [(scorer, c.name, s) for c, s in pairs])
            grouped: dict[Config, dict] = {c: {} for c in configs}
            for (c, s), r in zip(pairs, results, strict=True):
                grouped[c][s] = r
            return {
                c: scorer.combine(r)
                | {"sequences": {s: scorer.combine({s: v})["mean_HOTA"] for s, v in r.items()}}
                for c, r in grouped.items()
            }

        for arm in args.arms:
            for seq in TUNE if args.tune_only else lengths:
                n = lengths[seq]
                got = len(read_detections(args.output / arm / f"detections/{seq}.txt"))
                if got != n:
                    raise SystemExit(f"{arm} covers {got} of {n} frames in {seq}")
            grid = [Config(c, r) for c, r in product(THRESHOLDS, RULES)]
            tuned = evaluate(arm, grid, TUNE)
            chosen = max(grid, key=lambda c: tuned[c]["mean_HOTA"])
            row: dict = {"chosen": chosen.name, "tuning": {c.name: r for c, r in tuned.items()}}
            report["arms"][arm] = row
            if args.tune_only:
                continue
            tests = [Config(), chosen]
            for n in args.intervals:
                tests += [Config(interval=n), Config(chosen.confidence, chosen.rule, n)]
            tests = list(dict.fromkeys(tests))
            row["test"] = {c.name: r for c, r in evaluate(arm, tests, TEST).items()}
            job = (args.data, args.output / arm / "detections", TEST, lengths)
            row["detection"] = pool.submit(
                _detections, (*job, sorted({0.4, chosen.confidence}))
            ).result()
    with (args.output / ("tuning.json" if args.tune_only else "results.json")).open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({arm: row["chosen"] for arm, row in report["arms"].items()}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("detect", help="save the detections of one detector")
    p.add_argument("data", type=Path, help="folder that contains training/image_02")
    p.add_argument("output", type=Path)
    p.add_argument("name", help="name of this detector in the results")
    p.add_argument("--runner", type=Path, default=Path("cpp/build/perceptloop-run"))
    p.add_argument("--model", type=Path, default=Path(".cache/onnx/ssdlite320.onnx"))
    source = p.add_mutually_exclusive_group()
    source.add_argument("--torch-python", type=Path, help="run PyTorch with this interpreter")
    source.add_argument("--labels", action="store_true", help="save the labels as detections")
    p.add_argument("--tiles", default="", help="as for perceptloop-run")
    p.add_argument("--input", default="", help="as for perceptloop-run")
    p.add_argument("--split", default="all", choices=("tune", "test", "all"))
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda", "tensorrt"))
    p.add_argument("--precision", choices=("fp32", "fp16"), help="as for perceptloop-run")
    p.add_argument("--engine-cache", type=Path, help="as for perceptloop-run")
    p.add_argument("--confidence", type=float, default=0.05)
    p.add_argument("--jobs", type=int, default=4, help="sequences to run at once")
    p.set_defaults(run=detect)
    p = commands.add_parser("score", help="tune, track and score saved detections")
    p.add_argument("data", type=Path, help="folder that contains training/label_02")
    p.add_argument("output", type=Path)
    p.add_argument("arms", nargs="+", help="names given to detect")
    p.add_argument("--tracker", type=Path, default=Path("cpp/build/perceptloop-track"))
    p.add_argument("--tune-only", action="store_true", help="leave the TEST sequences unseen")
    p.add_argument("--intervals", type=int, nargs="*", default=[2, 3, 5])
    p.add_argument("--jobs", type=int, default=min(24, os.cpu_count() or 1))
    p.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
