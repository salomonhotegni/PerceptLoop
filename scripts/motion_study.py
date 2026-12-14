"""Paired tracking replay with identical SSDLite measurements and fixed delays."""

import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml
from realtime import save
from study import sha, write

from perceptloop.core import settings
from perceptloop.datasets import davis
from perceptloop.inference import SSDLite, doctor
from perceptloop.statistics import paired_interval
from perceptloop.tracking import Tracker


def replay(seq, measurements, flow, delay):
    tracker = Tracker(flow=flow)
    pending = None
    rows = []
    costs = []
    for i, image in enumerate(seq.images()):
        start = perf_counter()
        t = i / seq.fps
        if pending and i == pending[0] + delay:
            j, tracker = pending
            tracker.update(j / seq.fps, measurements[j])
            pending = None
        if flow:
            tracker.prepare(image, t)
        if i in measurements and delay:
            if pending:
                raise ValueError("Overlapping delayed observations")
            pending = (i, tracker.fork())
        tracks = tracker.update(t, None if delay else measurements.get(i))
        costs.append((perf_counter() - start) * 1000)
        rows.append(
            dict(frame=i, tracks=[dict(id=s.id, box=s.box) for s in tracks if s.label == seq.label])
        )
    return rows, costs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    p.add_argument("--eval-python", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    root = args.output
    spec = yaml.safe_load(Path("configs/experiments/robust.yaml").read_text())
    labels = (
        spec["holdout"] | yaml.safe_load(Path("configs/experiments/davis.yaml").read_text())["val"]
    )
    cfg = settings("local_4gb", device=args.device)
    model = SSDLite(cfg)
    root.mkdir(parents=True)
    inputs = {}
    costs = {}
    for index, (name, label) in enumerate(labels.items()):
        seq = davis(args.data, name, label, fps=24, ids=tuple(spec["ids"].get(name, [1])))
        score = root / "trials" / name / "score"
        score.mkdir(parents=True)
        save(
            score / "truth.jsonl",
            [
                dict(frame=i, tracks=[dict(id=k, box=b) for k, b in row.items()])
                for i, row in enumerate(seq.truth)
            ],
        )
        for _ in range(5):
            model.predict(cv2.imread(str(seq.paths[0])))
        detections = {i: model.predict(im) for i, im in enumerate(seq.images()) if i % 4 == 0}
        if model.device != cfg.device:
            raise RuntimeError("Device fallback")
        inputs[name] = dict(
            digest=seq.digest, frames=len(seq.paths), calls=len(detections), label=label
        )
        for delay in (0, 2):
            for flow in [False, True] if index % 2 == 0 else [True, False]:
                key = ("flow" if flow else "baseline") + str(delay)
                rows, times = replay(seq, detections, flow, delay)
                costs.setdefault(key, []).extend(times)
                save(score / f"{key}.jsonl", rows)
        print(name, len(seq.paths), flush=True)
    write(
        root / "manifest.json",
        dict(
            environment=doctor(),
            inputs=inputs,
            fps=24,
            interval=4,
            files={str(f): sha(f) for f in [Path(__file__), *Path("src/perceptloop").glob("*.py")]},
        ),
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
    write(root / "metrics.json", metrics)
    summary = {}
    for delay in ("0", "2"):
        paired = {}
        for metric in ("HOTA", "IDF1", "IDSW"):
            a, b = (
                {n: r[k + delay][metric] for n, r in metrics.items()} for k in ("flow", "baseline")
            )
            paired[metric] = dict(
                flow=float(np.mean(list(a.values()))),
                baseline=float(np.mean(list(b.values()))),
                **paired_interval(a, b, 71, 10000),
            )
        summary[delay] = paired
    write(
        root / "summary.json",
        dict(paired=summary, p95_ms={k: float(np.percentile(v, 95)) for k, v in costs.items()}),
    )


if __name__ == "__main__":
    main()
