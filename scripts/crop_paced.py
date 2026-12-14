"""Time live scheduling separately from the fixed-budget replay controls."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from calibration_data import sequences
from realtime import replay
from study import sha, write

from perceptloop.core import settings
from perceptloop.inference import SSDLite
from perceptloop.pipeline import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--prior", type=Path, default=Path("runs/confidence14"))
    parser.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    args = parser.parse_args()
    root = args.root
    meta = json.loads((root / "evaluation.json").read_text())
    clips = ["bear", "boat", "horsejump-low", "sheep"]
    seqs, _ = sequences(args.data, [(n,) for n in clips])
    path = root / "crop.json"
    cal = args.prior / "calibration.json"
    if any(s.digest != meta["inputs"][n] for n, s in seqs.items()) or any(
        sha(p) != next(v for k, v in meta["files"].items() if k.endswith(p.name))
        for p in (path, cal)
    ):
        raise ValueError("Replay input changed")
    device = json.loads((root / "training.json").read_text())["device"]
    cfg = settings(
        "local_4gb",
        device=device,
        policy="resource",
        appearance="adaptive",
        match_calibration=str(cal),
        async_inference=True,
        selective_recovery=True,
    )
    model = SSDLite(cfg)
    trials = []
    with TemporaryDirectory(dir=root) as temp:
        video = Path(temp) / "paced.avi"
        replay(video, list(seqs.values()), 30, 10)
        for mode in ("heuristic", "rollout", "rollout", "heuristic"):
            row = run(
                str(video),
                replace(cfg, crop_model=str(path) if mode == "rollout" else None),
                model,
                headless=True,
                warmup=5,
            )
            if (
                row["mode"] != "paced"
                or row["device"] != device
                or row["captured"] != 300
                or row["pending"]
                or row["processed"] != row["inferred"] + row["skipped"]
            ):
                raise RuntimeError("Incomplete trial")
            print(
                mode,
                row["inferred"],
                row["recovery_calls"],
                row["rerouted_crops"],
                row["delivery_p95_ms"],
                row["stale"],
                row["dropped"],
                flush=True,
            )
            trials.append(dict(mode=mode, result=row))
    write(
        root / "paced.json",
        dict(clips=clips, fps=30, seconds=10, script=sha(Path(__file__)), trials=trials),
    )


if __name__ == "__main__":
    main()
