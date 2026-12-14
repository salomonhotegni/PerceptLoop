"""Matched restart trials and paced production replay, batch one."""

import argparse
import gc
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import yaml
from gallery_study import TEST, panel, targets, window
from realtime import replay
from study import sha, write

from perceptloop.core import settings
from perceptloop.datasets import davis
from perceptloop.inference import SSDLite, doctor
from perceptloop.pipeline import run

MODES = ("color", "hybrid", "adaptive")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True)
    labels, ids = {}, {}
    for config in ("davis", "value", "robust"):
        spec = yaml.safe_load(Path(f"configs/experiments/{config}.yaml").read_text())
        for split in ("train", "val", "holdout"):
            labels.update(spec.get(split, {}))
        ids.update(spec.get("ids", {}))
    seqs = {
        n: davis(args.data, n, labels[n], fps=24, ids=(ids.get(n, [1])[0],)) for n in targets(TEST)
    }
    files = [
        Path(__file__),
        Path("scripts/gallery_study.py"),
        Path("scripts/realtime.py"),
        *Path("src/perceptloop").glob("*.py"),
    ]
    write(
        root / "manifest.json",
        dict(
            environment=doctor(),
            inputs={n: s.digest for n, s in seqs.items()},
            files={str(f): sha(f) for f in files},
            groups=TEST,
            device=args.device,
        ),
    )
    model = SSDLite(settings("local_4gb", device=args.device, appearance="hybrid"))
    detections = {}
    for name, seq in seqs.items():
        for side in (0, 1):
            for i in window(seq, side, True):
                detections[name, i] = model.predict(
                    cv2.imread(str(seq.paths[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                )
        if model.device != args.device:
            raise RuntimeError("Device fallback")
    del model
    gc.collect()
    results = {}
    for mode in MODES:
        counts = Counter()
        row = panel(TEST, mode, 0, 0.96, seqs, ids, detections, root, True, counts)
        results[mode] = dict(**row, events=dict(counts))
        print(mode, {k: v for k, v in results[mode].items() if k != "trials"}, flush=True)
    write(root / "recognition.json", results)
    trials = []
    clips = ["car-roundabout", "dog", "horsejump-high", "blackswan"]
    with TemporaryDirectory(dir=root) as temp:
        video = Path(temp) / "paced.avi"
        replay(video, [seqs[n] for n in clips], 30, 10)
        for mode in MODES + MODES[::-1]:
            cfg = settings(
                "local_4gb",
                device=args.device,
                appearance=mode,
                policy="resource",
                async_inference=True,
            )
            model = SSDLite(cfg)
            r = run(str(video), cfg, model, headless=True, offline=False, warmup=5)
            if (
                r["device"] != args.device
                or r["captured"] != 300
                or r["pending"]
                or r["mode"] != "paced"
            ):
                raise RuntimeError("Incomplete paced run")
            trials.append(dict(mode=mode, result=r))
            print(
                mode,
                r["end_to_end_ms"],
                r["delivery_p95_ms"],
                r["dropped"],
                r["memory_events"],
                flush=True,
            )
            del model
            gc.collect()
    write(root / "paced.json", dict(clips=clips, fps=30, seconds=10, trials=trials))


if __name__ == "__main__":
    main()
