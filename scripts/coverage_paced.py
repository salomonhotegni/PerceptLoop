"""Measure the production recovery path with the same paced video for both modes."""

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
    parser.add_argument("--selective", action="store_true")
    parser.add_argument("--prior", type=Path, default=Path("runs/confidence14"))
    parser.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    args = parser.parse_args()
    meta = json.loads((args.root / "manifest.json").read_text())
    clips = ["rallye", "libby", "drift-chicane", "mbike-trick"]
    seqs, _ = sequences(args.data, [(n,) for n in clips])
    path = args.prior / "calibration.json"
    if any(s.digest != meta["inputs"][n] for n, s in seqs.items()) or sha(path) != next(
        v for k, v in meta["files"].items() if k.endswith("calibration.json")
    ):
        raise ValueError("Inputs changed")
    device = json.loads((args.prior / "manifest.json").read_text())["device"]
    cfg = settings(
        "local_4gb",
        device=device,
        policy="resource",
        appearance="adaptive",
        match_calibration=str(path),
        async_inference=True,
    )
    model = SSDLite(cfg)
    trials = []
    with TemporaryDirectory(dir=args.root) as temp:
        video = Path(temp) / "paced.avi"
        replay(video, list(seqs.values()), 30, 10)
        modes = ["off", "center"] + (["selective"] if args.selective else [])
        for mode in modes + modes[::-1]:
            enabled = mode == "center"
            row = run(
                str(video),
                replace(cfg, recovery=enabled, selective_recovery=mode == "selective"),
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
                row["delivery_p95_ms"],
                row["inferred"],
                row["recovery_calls"],
                row["stale"],
                row["dropped"],
                flush=True,
            )
            trials.append(dict(mode=mode, recovery=enabled, result=row))
    write(
        args.root / "paced.json",
        dict(clips=clips, fps=30, seconds=10, script=sha(Path(__file__)), trials=trials),
    )


if __name__ == "__main__":
    main()
