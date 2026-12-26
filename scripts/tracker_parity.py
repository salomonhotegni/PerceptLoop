"""Compare the C++ tracker with perceptloop.tracking on the detections from real video."""

import argparse
import json
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from perceptloop.core import Detection, Image
from perceptloop.flow import Motion
from perceptloop.tracking import Box, Track, Tracker
from perceptloop.views import Looks

TIE_PX = 1e-9
VARIANTS = {
    "default": {},
    "flow": {"flow": True},
    "weak": {"start_confidence": 0.5, "weak_iou": 0.3},
    "look": {"start_confidence": 0.5, "weak_iou": 0.3},
    "recover-overlap": {"recover_overlap": True, "confirmed_miss_limit": 6, "hide_stale": True},
    "recover-last": {
        "recover_last_observation": True,
        "reset_recovered_motion": True,
        "max_age": 0.5,
    },
}


@dataclass
class Step:
    t: float
    detections: list[Detection] | None
    region: Box | None = None
    motion: Motion | None = None
    looks: dict[Box, np.ndarray] | None = None


@dataclass
class Reference:
    """Tracks from the Python tracker, with each unrounded top-left corner by track ID."""

    tracks: list[Track]
    corners: dict[int, tuple[float, float]]


@dataclass
class Difference:
    tracks: int = 0
    rounding_ties: int = 0
    mismatches: list[str] = field(default_factory=list)
    max_float_error: float = 0.0


def arguments(options: dict) -> list[str]:
    args = []
    for name, value in options.items():
        flag = "--" + name.replace("_", "-")
        if value is True:
            args.append(flag)
        elif value is not False:
            args += [flag, repr(value)]
    return args


def encode(steps: Iterable[Step]) -> str:
    lines = []
    for s in steps:
        lines.append(f"frame {s.t!r} {'predict' if s.detections is None else 'detect'}")
        for d in s.detections or []:
            lines.append(f"det {' '.join(map(str, d.box))} {d.confidence!r} {d.label}")
            if s.looks and (look := s.looks.get(d.box)) is not None:
                lines.append(f"look {' '.join(repr(float(v)) for v in look)}")
        if s.region:
            lines.append(f"region {' '.join(map(str, s.region))}")
        if s.motion:
            lines.append("motion")
            if s.motion.camera:
                lines.append("camera {!r} {!r}".format(*s.motion.camera))
            for uid, (dx, dy) in s.motion.local.items():
                lines.append(f"local {uid} {dx!r} {dy!r}")
    return "\n".join(lines) + "\n"


def decode(text: str, frames: int) -> list[list[tuple]]:
    result: list[list[tuple]] = [[] for _ in range(frames)]
    for line in text.splitlines():
        p = line.split(" ", 12)
        exact = (int(p[1]), p[12], tuple(map(int, p[2:6])), p[7] == "1", p[8] == "1", int(p[9]))
        result[int(p[0])].append((exact, tuple(map(float, (p[6], p[10], p[11])))))
    return result


def tie(expected: Box, actual: Box, corner: tuple[float, float]) -> bool:
    """Whether boxes differ only because a coordinate sits on a half-pixel rounding tie.

    OpenCV solves for the Kalman gain with an SVD, so the last bits of a position can differ.
    """
    for k in (0, 1):
        shift = actual[k] - expected[k]
        if actual[k + 2] - expected[k + 2] != shift or abs(shift) > 1:
            return False
        if shift and abs(corner[k] % 1 - 0.5) > TIE_PX:
            return False
    return True


def compare(expected: list[Reference], actual: list[list[tuple]]) -> Difference:
    """Every field except the floats must match, apart from half-pixel rounding ties."""
    diff = Difference()
    for i, (reference, got) in enumerate(zip(expected, actual, strict=True)):
        want = reference.tracks
        rows = [
            (
                (t.id, t.label, t.box, t.observed, t.confirmed, t.misses),
                (t.last_confidence, t.age_since_seen, t.sigma_px),
            )
            for t in want
        ]
        diff.tracks += len(rows)
        a, b = [r[0] for r in rows], [g[0] for g in got]
        if a != b:
            same = [r[:2] + r[3:] for r in a] == [r[:2] + r[3:] for r in b]
            if not same or not all(
                tie(x[2], y[2], reference.corners[x[0]]) for x, y in zip(a, b, strict=True)
            ):
                diff.mismatches.append(f"frame {i}: {a} != {b}")
                continue
            diff.rounding_ties += sum(x != y for x, y in zip(a, b, strict=True))
        for (_, a), (_, b) in zip(rows, got, strict=True):
            error = max(abs(x - y) for x, y in zip(a, b, strict=True))
            diff.max_float_error = max(diff.max_float_error, error)
    return diff


def replay(binary: Path, steps: list[Step], expected: list[Reference], options: dict) -> Difference:
    run = subprocess.run(
        [str(binary), *arguments(options)],
        input=encode(steps),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return compare(expected, decode(run.stdout, len(steps)))


def python_tracks(
    steps: list[Step], options: dict, images: Iterable[Image] | None = None
) -> list[Reference]:
    """Run the reference tracker. With images, record the flow estimate in each step."""
    tracker = Tracker(**options)
    result = []
    for step, image in zip(steps, images or [None] * len(steps), strict=True):
        if image is not None:
            tracker.prepare(image, step.t)
            step.motion = tracker.motion
        else:
            tracker.motion = step.motion
        look = step.looks.get if step.looks is not None else None
        tracks = tracker.update(step.t, step.detections, step.region, look=look)
        corners = {}
        for s in tracker.states:
            (x, y), (left, top, r, b) = s.filter.statePost[:2, 0], s.last.box
            corners[s.id] = (x - (r - left) / 2, y - (b - top) / 2)
        result.append(Reference(tracks, corners))
    return result


def frames(source: Path) -> Iterator[Image]:
    if source.is_dir():
        for path in sorted(p for p in source.iterdir() if p.suffix in (".jpg", ".png")):
            yield cv2.imread(str(path))
        return
    cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    try:
        while (item := cap.read())[0]:
            yield item[1]
    finally:
        cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="perceptloop-track executable")
    parser.add_argument(
        "sources", type=Path, nargs="+", help="videos or folders of .jpg or .png frames"
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--interval", type=int, default=1, help="run the detector every N frames")
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--limit", type=int, default=0, help="stop after N frames per source")
    args = parser.parse_args()

    from perceptloop.core import settings
    from perceptloop.inference import SSDLite

    detector = SSDLite(settings("cpu", device=args.device, confidence=args.confidence))
    report, failed = {}, False
    for source in args.sources:
        steps = []
        for i, image in enumerate(frames(source)):
            if args.limit and i >= args.limit:
                break
            found = detector.predict(image) if i % args.interval == 0 else None
            steps.append(Step(i / args.fps, found))
        if not steps:
            parser.error(f"No frames in {source}")
        row = {"frames": len(steps), "detections": sum(len(s.detections or []) for s in steps)}
        for name, options in VARIANTS.items():
            for step in steps:
                step.motion = step.looks = None
            images = (im for im, _ in zip(frames(source), steps, strict=False))
            if name == "look":
                for step, image in zip(steps, images, strict=True):
                    looks = Looks(image)
                    step.looks = {d.box: looks.view(d.box) for d in step.detections or []}
            expected = python_tracks(steps, options, images if options.get("flow") else None)
            diff = replay(args.binary, steps, expected, options)
            failed |= bool(diff.mismatches)
            row[name] = {
                "tracks": diff.tracks,
                "mismatched_frames": len(diff.mismatches),
                "rounding_ties": diff.rounding_ties,
                "first_mismatch": diff.mismatches[:1],
                "max_float_error": diff.max_float_error,
            }
        report[str(source)] = row
    print(json.dumps(report, indent=2))
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
