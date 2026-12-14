"""Exercise the production capture queue at two controlled source rates."""

import argparse
import json
import random
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import cv2
from report import build
from study import sha, write

from perceptloop.core import settings
from perceptloop.datasets import davis
from perceptloop.inference import SSDLite
from perceptloop.pipeline import run


def summarize(trials):
    summary = []
    for fps, policy in sorted({(t["fps"], t["policy"]) for t in trials}):
        rows = [t["result"] for t in trials if t["fps"] == fps and t["policy"] == policy]
        summary.append(
            dict(
                fps=fps,
                policy=policy,
                repeats=len(rows),
                p95=mean(r["end_to_end_ms"]["p95"] for r in rows),
                **{
                    k: sum(r[k] for r in rows)
                    for k in ("captured", "processed", "dropped", "inferred", "skipped")
                },
            )
        )
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    args = p.parse_args()
    root = args.root
    folder = root / "study"
    meta = json.loads((folder / "manifest.json").read_text())
    spec = meta["spec"]
    name = "bmx-trees"
    seq = davis(args.data, name, spec["holdout"][name], fps=spec["fps"])
    if seq.digest != meta["inputs"][name]:
        raise ValueError("Source changed")
    configs = {}
    for k in ("timer", "selected", "spline"):
        path = root / ("model.json" if k == "selected" else f"{k}.json")
        if sha(path) != meta["models"][k]["sha"]:
            raise ValueError("Predictor changed")
        configs[k] = settings(
            "local_4gb",
            device=meta["device"],
            tracking=True,
            policy="learned",
            value_model=str(path),
            budget_hz=6,
        )
    detector = SSDLite(configs["selected"])
    rng = random.Random(spec["seed"])
    trials = []
    with TemporaryDirectory(dir=folder) as temp:
        for fps in (24, 60):
            video = Path(temp) / f"{fps}.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), fps, (854, 480))
            try:
                if not writer.isOpened():
                    raise RuntimeError("Unavailable MJPG encoder")
                for image in seq.images():
                    writer.write(cv2.resize(image, (854, 480)))
            finally:
                writer.release()
            order = list(configs)
            rng.shuffle(order)
            for k in order + order[::-1]:
                r = run(
                    str(video),
                    configs[k],
                    detector,
                    headless=True,
                    offline=False,
                    warmup=spec["warmup"],
                )
                if (
                    r["mode"] != "paced"
                    or r["device"] != meta["device"]
                    or r["captured"] != len(seq.paths)
                    or r["pending"]
                    or r["inferred"] + r["skipped"] != r["processed"]
                ):
                    raise RuntimeError("Incomplete paced run")
                trials.append(dict(fps=fps, policy=k, result=r))
                print(fps, k, r["processed"], r["dropped"], flush=True)
    write(folder / "paced.json", dict(source=name, trials=trials, summary=summarize(trials)))
    print(build(folder))


if __name__ == "__main__":
    main()
