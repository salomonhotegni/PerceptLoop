"""Paced A/B replay with complete-timeline and one-frame-deadline scores."""

import argparse
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from study import sha, write

from perceptloop.core import settings
from perceptloop.datasets import davis
from perceptloop.inference import SSDLite, doctor
from perceptloop.pipeline import run


def timeline(rows, labels, fps):
    """Emit no tracks for missing outputs. Never apply future corrections retroactively."""
    complete = []
    timely = []
    cursor = 0
    for i, label in enumerate(labels):
        tracks = []
        late = False
        if cursor < len(rows) and rows[cursor]["frame"] == i:
            row = rows[cursor]
            cursor += 1
            tracks = [dict(id=t["id"], box=t["box"]) for t in row["tracks"] if t["label"] == label]
            late = row["end_to_end_ms"] > 1000 / fps
        complete.append(dict(frame=i, tracks=tracks))
        timely.append(dict(frame=i, tracks=[] if late else tracks))
    if cursor != len(rows):
        raise ValueError("Invalid trace frame order or index")
    return complete, timely


def save(path, rows):
    with path.open("x") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def replay(video, seqs, fps, seconds):
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), fps, (854, 480))
    truth = []
    labels = []
    segment = 0
    try:
        if not writer.isOpened():
            raise RuntimeError("Unavailable MJPG encoder")
        while len(labels) < fps * seconds:
            seq = seqs[segment % len(seqs)]
            for image, gt in zip(seq.images(), seq.truth, strict=True):
                if len(labels) >= fps * seconds:
                    break
                h, w = image.shape[:2]
                writer.write(cv2.resize(image, (854, 480)))
                tracks = [
                    dict(
                        id=segment * 256 + uid,
                        box=[x * 854 / w, y * 480 / h, r * 854 / w, b * 480 / h],
                    )
                    for uid, (x, y, r, b) in gt.items()
                ]
                truth.append(dict(frame=len(labels), tracks=tracks))
                labels.append(seq.label)
            segment += 1
    finally:
        writer.release()
    return truth, labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--previous", type=Path, default=Path("runs/robust7"))
    p.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument(
        "--compare-flow",
        action="store_true",
        help="Compare two asynchronous runs with and without optical flow",
    )
    p.add_argument("--eval-python", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.seconds <= 120:
        p.error("seconds must be 1 through 120")
    root = args.output
    previous = args.previous
    meta = json.loads((previous / "study" / "manifest.json").read_text())
    spec = meta["spec"]
    seqs = [
        davis(args.data, n, spec["holdout"][n], fps=24, ids=tuple(spec["ids"].get(n, [1])))
        for n in ("bmx-trees", "cat-girl", "mallard-fly", "sheep")
    ]
    path = previous / "spline.json"
    if sha(path) != meta["models"]["spline"]["sha"] or any(
        seq.digest != meta["inputs"][seq.name] for seq in seqs
    ):
        raise ValueError("Model or data changed")
    cfg = settings(
        "local_4gb",
        device=meta["device"],
        tracking=True,
        policy="learned",
        value_model=str(path),
        budget_hz=6,
    )
    detector = SSDLite(cfg)
    if detector.device != cfg.device:
        raise RuntimeError("Device fallback")
    root.mkdir(parents=True)
    write(
        root / "manifest.json",
        dict(
            environment=doctor(),
            seconds=args.seconds,
            compare_flow=args.compare_flow,
            model=sha(path),
            inputs={s.name: s.digest for s in seqs},
            files={str(f): sha(f) for f in [Path(__file__), *Path("src/perceptloop").glob("*.py")]},
        ),
    )
    results = {}
    with TemporaryDirectory(dir=root) as temp:
        for fps in (30, 60):
            video = Path(temp) / f"{fps}.avi"
            truth, labels = replay(video, seqs, fps, args.seconds)
            folder = root / "trials" / str(fps)
            score = folder / "score"
            score.mkdir(parents=True)
            save(score / "truth.jsonl", truth)
            results[str(fps)] = {}
            for enabled in (False, True) if fps == 30 else (True, False):
                async_mode = args.compare_flow or enabled
                flow = args.compare_flow and enabled
                key = (
                    ("flow" if flow else "baseline")
                    if args.compare_flow
                    else ("async" if async_mode else "sync")
                )
                trace = folder / f"{key}.jsonl"
                result = run(
                    str(video),
                    replace(cfg, async_inference=async_mode, flow=flow),
                    detector,
                    headless=True,
                    warmup=5,
                    trace=trace,
                )
                rows = [json.loads(line) for line in trace.read_text().splitlines()]
                if (
                    result["captured"] != len(labels)
                    or result["pending"]
                    or result["processed"] != len(rows)
                    or result["device"] != cfg.device
                    or result["inferred"] != result["inference_samples"]
                ):
                    raise RuntimeError("Incomplete replay")
                complete, timely = timeline(rows, labels, fps)
                save(score / f"{key}.jsonl", complete)
                save(score / f"{key}_timely.jsonl", timely)
                result["on_time"] = sum(r["end_to_end_ms"] <= 1000 / fps for r in rows)
                result["trace_sha256"] = sha(trace)
                results[str(fps)][key] = result
                write(folder / f"{key}.json", result)
                print(
                    fps, key, result["processed"], result["dropped"], result["on_time"], flush=True
                )
    metrics = json.loads(
        subprocess.check_output(
            [
                str(args.eval_python),
                str(Path(__file__).with_name("evaluate.py")),
                str(root / "trials"),
                "--batch",
            ],
            text=True,
        )
    )
    for fps, trials in results.items():
        for key, row in trials.items():
            row.update(metrics[fps][key], timely=metrics[fps][key + "_timely"])
    write(root / "summary.json", results)


if __name__ == "__main__":
    main()
