"""Run independent, paced, full-inference memory trials on a synthetic 720p source."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


def fixture(path: Path, seconds: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    if not writer.isOpened():
        raise RuntimeError("MJPG unavailable")
    try:
        for i in range(10 * seconds):
            image = np.zeros((720, 1280, 3), np.uint8)
            x = (i * 8) % 1100
            cv2.rectangle(image, (x, 300), (x + 120, 420), (255, 160, 40), -1)
            writer.write(image)
    finally:
        writer.release()


def trial(path: Path, root: Path, device: str, index: int, seconds: int) -> None:
    stem = root / f"{device}-{index}"
    trace = stem.with_suffix(".jsonl")
    command = [
        sys.executable,
        "-m",
        "perceptloop",
        "benchmark",
        "--backend",
        "ssdlite",
        "--source",
        str(path),
        "--device",
        device,
        "--tracking",
        "--paced",
        "--warmup",
        "10",
        "--trace",
        str(trace),
    ]
    with stem.with_suffix(".log").open("x") as log:
        report = json.loads(subprocess.check_output(command, text=True, stderr=log))
    if report["device"] != device or report["seconds"] < seconds - 0.1:
        raise RuntimeError(f"Trial incomplete or device changed: {stem}")
    stats = []
    delays = []
    with trace.open() as f:
        for line in f:
            row = json.loads(line)
            delays.append(row["end_to_end_ms"])
            if row["resources"]:
                stats.append(row["resources"])
    report["all_e2e_ms"] = np.percentile(delays, [50, 95, 99]).tolist()
    for key in ("rss_mib", "allocated_mib", "reserved_mib"):
        values = [s[key] for s in stats if key in s]
        if values:
            n = max(1, min(60, len(values) // 3))
            report[key + "_first_last_median"] = [
                float(np.median(v)) for v in (values[:n], values[-n:])
            ]
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(stem, report["seconds"], report.get("rss_mib_first_last_median"), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--seconds", type=int, default=600)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--devices", nargs="+", choices=["cuda", "cpu"], default=["cuda", "cpu"])
    args = p.parse_args()
    if args.seconds < 3 or args.repeats < 1:
        p.error("Use at least three seconds and one repeat")
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "soak.avi"
        fixture(path, args.seconds)
        for device in args.devices:
            for index in range(args.repeats):
                trial(path, args.output, device, index, args.seconds)


if __name__ == "__main__":
    main()
