"""Generate a deterministic 720p fixture, run the installed CLI, discard the clip."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


def clip(path: Path, count: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    if not writer.isOpened():
        raise RuntimeError("MJPG encoder unavailable")
    try:
        for i in range(count):
            image = np.zeros((720, 1280, 3), np.uint8)
            x = 10 * i % 1100
            cv2.rectangle(image, (x, 300), (x + 120, 420), (255, 160, 40), -1)
            writer.write(image)
    finally:
        writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--backend", default="mock")
    args, extra = parser.parse_known_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "smoke.avi"
        clip(path, args.frames)
        cmd = [
            sys.executable,
            "-m",
            "perceptloop",
            "benchmark",
            "--source",
            str(path),
            "--backend",
            args.backend,
            *extra,
        ]
        data = json.loads(subprocess.check_output(cmd, text=True))
        print(json.dumps(data, indent=2))
        if (
            data["processed"] != args.frames
            or data["inferred"] + data["skipped"] != args.frames
            or data["dropped"]
            or data["rendered"]
        ):
            raise SystemExit("Expected complete headless offline playback")
