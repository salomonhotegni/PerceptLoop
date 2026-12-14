"""Replay a pinned prefix and evaluate the existing selected crossing region."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from crossing import BOXES

from perceptloop.core import settings
from perceptloop.inference import SSDLite, doctor
from perceptloop.pipeline import run


def crossing(trace: Path, output: Path) -> None:
    with trace.open() as f, output.open("x") as out:
        for line in f:
            row = json.loads(line)
            i = row["frame"] - 124
            if 0 <= i < len(BOXES):
                tracks = []
                for s in row["tracks"]:
                    x, y, r, b = s["box"]
                    if (
                        s["label"] == "person"
                        and 488 <= (x + r) / 2 < 736
                        and 196 <= (y + b) / 2 < 336
                    ):
                        tracks.append(dict(id=s["id"], box=[x - 488, y - 196, r - 488, b - 196]))
                out.write(json.dumps(dict(frame=i, tracks=tracks)) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    with args.video.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf":
        raise ValueError("Expected OpenCV 4.11.0 vtest.avi")
    root = args.output
    subset = root / "crossing"
    subset.mkdir(parents=True, exist_ok=False)
    with (subset / "truth.jsonl").open("x") as f:
        for i, boxes in enumerate(BOXES):
            f.write(
                json.dumps(dict(frame=i, tracks=[dict(id=j, box=b) for j, b in enumerate(boxes)]))
                + "\n"
            )
    detector = SSDLite(settings("local_4gb", device=args.device))
    env = doctor()
    for name in ("full", "uncertainty", "resource", "roi", "paced"):
        cfg = settings(
            "local_4gb",
            device=args.device,
            tracking=True,
            policy=name if name in ("full", "uncertainty") else "resource",
            roi=name in ("roi", "paced"),
            budget_hz=6,
        )
        trace = root / f"{name}.jsonl"
        report = run(
            str(args.video),
            cfg,
            detector,
            headless=True,
            offline=name != "paced",
            limit=180,
            warmup=5,
            trace=trace,
        )
        if report["device"] != args.device or report["processed"] != 180:
            raise RuntimeError(f"Device fallback or incomplete {name}")
        report.update(config=asdict(cfg), environment=env, source_sha256=digest)
        (root / f"{name}.json").write_text(json.dumps(report, indent=2))
        if name != "paced":
            crossing(trace, subset / trace.name)
        print(
            name,
            report["inferred"],
            report["roi_calls"],
            report["dropped"],
            report["end_to_end_ms"],
            flush=True,
        )


if __name__ == "__main__":
    main()
