"""Compare perceptloop-run with the PyTorch detector: same detections, then matched timing.

Every arm runs in its own process on the same frames, batch one, FP32, in the order
A B C C B A. Times cover one call from a decoded BGR frame to final boxes. Decoding,
model loading and warmup are excluded.

On recent NVIDIA GPUs both runtimes default to TF32 convolutions, which round differently.
Scores move by a few thousandths and near-tied boxes can swap. On CUDA the detections are
therefore checked in two extra, untimed runs with TF32 off.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from ssd_reference import merge_tiles, parse_tiles, tile_boxes
from tracker_parity import frames


def worker(args: argparse.Namespace) -> None:
    import torch

    from perceptloop.core import settings
    from perceptloop.inference import SSDLite

    if args.threads:
        torch.set_num_threads(args.threads)
    detector = SSDLite(
        settings("cpu", device=args.device, confidence=args.confidence),
        cuda_byte_upload=args.worker == "torch-byte-upload",
    )
    if detector.device != args.device:
        raise SystemExit(f"{args.device} is not available")

    def predict(image: np.ndarray) -> list[tuple]:
        rows = parse_tiles(args.tiles) if args.tiles else []
        tiles = tile_boxes(image.shape[:2], rows)
        found = [
            [(d.box, d.label, d.confidence) for d in detector.predict(image[t:b, x:r])]
            for x, t, r, b in tiles
        ]
        return merge_tiles(found, tiles, image.shape[:2]) if rows else found[0]

    times, lines = [], []
    for i, image in enumerate(frames(args.sources[0])):
        if args.limit and i >= args.limit:
            break
        if i == 0:
            for _ in range(args.warmup):
                predict(image)
        start = perf_counter()
        found = predict(image)
        times.append((perf_counter() - start) * 1000)
        lines.append("frame 0 detect")
        for box, label, score in found:
            lines.append(f"det {' '.join(map(str, box))} {score!r} {label}")
    args.detections.write_text("\n".join(lines) + "\n", encoding="utf-8")
    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    print(json.dumps({"detector_ms": {"mean": np.mean(times), "p50": p50, "p95": p95, "p99": p99}}))


def read(path: Path) -> list[list[tuple]]:
    result: list[list[tuple]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("frame"):
            result.append([])
        else:
            p = line.split(" ", 6)
            result[-1].append((tuple(map(int, p[1:5])), p[6], float(p[5])))
    return result


def differences(reference: list, candidate: list, confidence: float) -> dict:
    from export_onnx import match

    row = {"frames": len(reference), "detections": sum(map(len, reference))}
    row |= {"max_box_px": 0, "max_score": 0.0, "unmatched": 0, "unmatched_max_score_margin": 0.0}
    for want, got in zip(reference, candidate, strict=True):
        diff = match(want, got)
        row["max_box_px"] = max(row["max_box_px"], diff["box_px"])
        row["max_score"] = max(row["max_score"], diff["score"])
        row["unmatched"] += len(diff["unmatched"])
        margins = [s - confidence for s in diff["unmatched"]]
        row["unmatched_max_score_margin"] = max([row["unmatched_max_score_margin"], *margins])
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runner", type=Path, help="perceptloop-run executable")
    parser.add_argument("model", type=Path, help="file from scripts/export_onnx.py")
    parser.add_argument(
        "sources", type=Path, nargs="+", help="videos or folders of .jpg or .png frames"
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for every arm")
    parser.add_argument("--tiles", default="", help="as for perceptloop-run")
    parser.add_argument("--limit", type=int, default=0, help="stop after N frames per source")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-box-px", type=int, default=1)
    parser.add_argument("--max-score", type=float, default=1e-3)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--detections", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return

    arms = ["torch", "torch-byte-upload", "cpp"] if args.device == "cuda" else ["torch", "cpp"]
    shared = ["--device", args.device, "--confidence", str(args.confidence)]
    shared += ["--threads", str(args.threads), "--limit", str(args.limit)]
    shared += ["--warmup", str(args.warmup)]
    shared += ["--tiles", args.tiles] if args.tiles else []
    report, failed = {}, False
    for source in args.sources:
        rows: dict[str, list] = {arm: [] for arm in arms}
        detections: dict[str, list] = {}
        with tempfile.TemporaryDirectory() as folder:
            order = [(arm, True) for arm in arms + arms[::-1]]
            if args.device == "cuda":
                order += [("torch", False), ("cpp", False)]
            exact = {}
            for k, (arm, timed) in enumerate(order):
                out = Path(folder) / f"{k}.txt"
                if arm == "cpp":
                    command = [str(args.runner), "--model", str(args.model)]
                    command += ["--source", str(source)]
                else:
                    command = [sys.executable, __file__, str(args.runner), str(args.model)]
                    command += [str(source), "--worker", arm]
                command += [*shared, "--detections", str(out)]
                env = os.environ if timed else os.environ | {"NVIDIA_TF32_OVERRIDE": "0"}
                run = subprocess.run(
                    command, stdout=subprocess.PIPE, text=True, check=True, env=env
                )
                found = read(out)
                if not timed:
                    exact[arm] = found
                    continue
                rows[arm].append(json.loads(run.stdout))
                if detections.setdefault(arm, found) != found:
                    print(f"{arm} is not repeatable on {source}", file=sys.stderr)
        checked = exact or detections
        diff = differences(checked["torch"], checked["cpp"], args.confidence)
        failed |= diff["max_box_px"] > args.max_box_px
        failed |= max(diff["max_score"], diff["unmatched_max_score_margin"]) > args.max_score
        report[str(source)] = {
            "cpp_against_torch": diff,
            "timed_runs_difference": differences(
                detections["torch"], detections["cpp"], args.confidence
            ),
            "detector_ms": {a: [r["detector_ms"] for r in rows[a]] for a in arms},
            "cpp_stage_mean_ms": [r["stage_mean_ms"] for r in rows["cpp"]],
        }
    print(json.dumps({"device": args.device, "passed": not failed, "sources": report}, indent=2))
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
