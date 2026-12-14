"""Deterministic policy challenge. No weights or user video required."""

import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from perceptloop.core import Detection, Image, settings
from perceptloop.pipeline import run
from perceptloop.tracking import Box, iou

FPS = 30
FRAMES = 120


def truth(i: int) -> dict[str, Box]:
    x = 20 + min(2 * i, 120)
    boxes = {"moving": (x, 20, x + 48, 60)}
    if i >= 76:
        boxes["small"] = (240, 125, 256, 141)
    return boxes


class WhiteBoxes:
    device = "cpu"
    precision = "uint8"

    def predict(self, image: Image) -> list[Detection]:
        mask = cv2.threshold(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 127, 255, cv2.THRESH_BINARY)[
            1
        ]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            result.append(Detection((x, y, x + w, y + h), "box", 1.0))
        return result

    def memory(self) -> dict[str, float]:
        return {}


def generate(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (320, 180))
    if not writer.isOpened():
        raise RuntimeError("Missing video encoder")
    try:
        for i in range(FRAMES):
            image = np.zeros((180, 320, 3), np.uint8)
            for x, y, r, b in truth(i).values():
                image[y:b, x:r] = 255
            writer.write(image)
    finally:
        writer.release()


def score(trace: Path) -> dict[str, object]:
    # The two targets occupy disjoint lanes. Match by descending IoU, one-to-one.
    identities: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    switches = matched = total = outputs = 0
    with trace.open() as f:
        for line in f:
            row = json.loads(line)
            i = row["frame"]
            expected = truth(i)
            total += len(expected)
            outputs += len(row["tracks"])
            candidates = sorted(
                (-iou(box, track["box"]), key, track["id"], track["observed"])
                for key, box in expected.items()
                for track in row["tracks"]
            )
            used = set()
            assigned = set()
            for cost, key, uid, observed in candidates:
                if cost > -0.5 or uid in used or key in assigned:
                    continue
                used.add(uid)
                assigned.add(key)
                matched += 1
                switches += int(key in identities and identities[key] != uid)
                identities[key] = uid
                if observed:
                    first_seen.setdefault(key, i)
    return dict(
        matched=matched,
        visible=total,
        unmatched_outputs=outputs - matched,
        id_switches=switches,
        small_delay_frames=first_seen["small"] - 76 if "small" in first_seen else None,
    )


def compare(output: Path | None = None) -> dict[str, dict[str, object]]:
    reports = {}
    if output:
        output.mkdir(parents=True, exist_ok=False)
        with (output / "truth.jsonl").open("x") as f:
            for i in range(FRAMES):
                row = dict(frame=i, tracks=[dict(id=k, box=b) for k, b in truth(i).items()])
                f.write(json.dumps(row) + "\n")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "challenge.avi"
        generate(path)
        for policy, interval in (
            ("full", 5),
            ("fixed", 5),
            ("fixed", 9),
            ("motion", 5),
            ("memory", 5),
        ):
            name = f"fixed-{interval}" if policy == "fixed" else policy
            trace = (output or Path(tmp)) / f"{name}.jsonl"
            report = run(
                str(path),
                settings("cpu", tracking=True, policy=policy, interval=interval),
                WhiteBoxes(),
                offline=True,
                headless=True,
                trace=trace,
            )
            if report["processed"] != FRAMES or report["dropped"]:
                raise RuntimeError("Incomplete challenge")
            reports[name] = {
                k: report[k] for k in ("inferred", "skipped", "reasons", "max_refresh_gap_ms")
            } | score(trace)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.output), indent=2))
