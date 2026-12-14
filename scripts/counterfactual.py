"""Training-only, paired four-frame interventions from independent Kalman snapshots."""

import argparse
import hashlib
import json
import random
from collections import Counter
from contextlib import closing
from copy import copy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
from policy_data import example

from perceptloop.core import Detection, Settings
from perceptloop.datasets import Sequence, davis
from perceptloop.episodes import Episodes
from perceptloop.inference import SSDLite
from perceptloop.memory import ObjectMemory
from perceptloop.scheduling import Load, Scheduler
from perceptloop.tracking import Tracker, iou

HORIZON = 4


def utility(tracker: Tracker, seq: Sequence, i: int, action: list[Detection] | None) -> float:
    """Single annotated instance. Extra same-class tracks count against quality."""
    branch = tracker.fork()
    scores = []
    for j in range(i, i + HORIZON):
        tracks = branch.update(j / seq.fps, action if j == i else None)
        boxes = [s.box for s in tracks if s.label == seq.label]
        target = seq.truth[j].get(1)
        if target is None:
            scores.append(float(not boxes))
        else:
            scores.append(2 * max((iou(target, b) for b in boxes), default=0) / (1 + len(boxes)))
    return sum(scores) / HORIZON


def collect(
    seq: Sequence, model: SSDLite, cfg: Settings, rng: random.Random, probability: float = 0.25
):
    tracker = Tracker()
    scheduler = Scheduler(cfg)
    with closing(Episodes(None, create=True)) as store:
        memory = ObjectMemory(store, cfg)
        for i, image in enumerate(seq.images()):
            if i + HORIZON > len(seq.paths):
                break
            t = i / seq.fps
            risk = memory.check(image, tracker.projected_boxes(t))
            d = copy(scheduler).decide(i, t, image, risk, uncertainty=tracker.uncertainty_at(t))
            features = example(
                dict(frame=i, load=asdict(Load()), memory_signal=risk, **asdict(d)), seq.name
            )["features"]
            # The rollout action is sampled before any current measurement or scoring.
            execute = i == 0 or d.full_gap_ms >= cfg.refresh_ms or rng.random() < probability
            start = perf_counter()
            detections = model.predict(image)
            ms = (perf_counter() - start) * 1000
            if model.device != cfg.device:
                raise RuntimeError("Device fallback")
            detect = utility(tracker, seq, i, detections)
            skip = utility(tracker, seq, i, None)
            if execute:
                scheduler.last_time = scheduler.last_full = t
                scheduler.last_index = i
                scheduler.reference = cv2.cvtColor(
                    cv2.resize(image, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
                )
                scheduler.observe(ms)
            tracks = tracker.update(t, detections if execute else None)
            memory.update(t, image, tracks, execute, detections=detections if execute else None)
            yield dict(
                sequence=seq.name,
                frame=i,
                features=features,
                targets=dict(detect=detect, skip=skip, gain=detect - skip, detector_ms=ms),
                rollout_detected=execute,
            )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    args = p.parse_args()
    root = args.study
    manifest = json.loads((root / "manifest.json").read_text())
    spec = manifest["spec"]
    if spec["train"].keys() & spec["val"].keys():
        raise ValueError("Overlapping splits")
    cfg = Settings(**json.loads((root / "selection.json").read_text())["settings"])
    rng = random.Random(spec["seed"])
    model = SSDLite(cfg)
    counts = Counter()
    path = root / "counterfactual.jsonl"
    with path.open("x") as out:
        for name, label in spec["train"].items():
            seq = davis(args.data, name, label, fps=spec["fps"])
            if seq.digest != manifest["inputs"][name]:
                raise ValueError("Sequence changed")
            for _ in range(spec["warmup"]):
                model.predict(cv2.imread(str(seq.paths[0])))
            for sample in collect(seq, model, cfg, rng):
                out.write(json.dumps(sample, allow_nan=False) + "\n")
                gain = sample["targets"]["gain"]
                counts["better" if gain > 0.01 else "worse" if gain < -0.01 else "similar"] += 1
    meta = dict(
        schema=1,
        split="train",
        seed=spec["seed"],
        horizon=HORIZON,
        counts=counts,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    with (root / "counterfactual.json").open("x") as f:
        json.dump(meta, f, indent=2)
    print(meta)


if __name__ == "__main__":
    main()
