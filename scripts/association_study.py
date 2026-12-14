"""Capture full detector observations on a development split and replay association."""

import argparse
import json
import os
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import yaml
from detector_pilot import CHECKPOINTS, Candidate
from independent import TARGETS
from realtime import replay, save
from study import sha, write

from perceptloop.core import Detection, settings
from perceptloop.datasets import davis
from perceptloop.inference import SSDLite, doctor
from perceptloop.tracking import Tracker

MODELS = ("ssdlite", "fasterrcnn")
DEV = Path("configs/experiments/value.yaml")
FPS = 24
VARIANTS = {
    "replay": {},
    "longer_misses": {"confirmed_miss_limit": 6},
    "overlap_recovery": {"recover_overlap": True},
    "dormant_six": {"confirmed_miss_limit": 6, "hide_stale": True},
    "dormant_nine": {"confirmed_miss_limit": 9, "hide_stale": True},
    "last_observation": {"recover_last_observation": True},
    "reset_recovered_motion": {"recover_last_observation": True, "reset_recovered_motion": True},
}
STRESS_TARGETS = {
    "dogs-jump": ("dog", (1, 2)),
    "sheep": ("sheep", (1, 2, 3, 4)),
    "night-race": ("car", (1, 2)),
    "cat-girl": ("cat", (2,)),
}


def open_video(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError("Cannot decode the development replay")
        while True:
            ok, image = capture.read()
            if not ok:
                break
            yield image
    finally:
        capture.release()


def observations(images, model, raw, labels=None):
    count = 0
    with raw.open("x", encoding="utf-8") as out:
        for frame, image in enumerate(images):
            started = perf_counter()
            detections = model.predict(image)
            service_ms = (perf_counter() - started) * 1000
            if model.device != "cuda" or model.precision != "fp32":
                raise RuntimeError(f"Unexpected detector fallback at frame {frame}")
            row = dict(
                frame=frame,
                service_ms=service_ms,
                detections=[
                    dict(box=d.box, label=d.label, confidence=d.confidence) for d in detections
                ],
            )
            if labels is not None:
                row["label"] = labels[frame]
            out.write(json.dumps(row, allow_nan=False) + "\n")
            count += 1
    return count


def capture(root, data, name, stress):
    import torch

    cfg = settings("local_4gb", device="cuda", precision="fp32", tracking=True, policy="full")
    spec = yaml.safe_load(DEV.read_text())
    targets = (
        STRESS_TARGETS if stress else {clip: (label, (1,)) for clip, label in spec["train"].items()}
    )
    fps = 30 if stress else FPS
    if TARGETS.keys() & targets.keys() or spec["fps"] != FPS:
        raise ValueError("Development split overlaps the frozen evaluation panel or changed rate")
    seqs = [davis(data, clip, label, fps=fps, ids=ids) for clip, (label, ids) in targets.items()]
    if len({seq.digest for seq in seqs}) != len(seqs):
        raise ValueError("Duplicate development sequences")
    file, digest = CHECKPOINTS[name]
    checkpoint = Path(os.getenv("PERCEPTLOOP_CACHE", ".cache")) / "checkpoints" / file
    if sha(checkpoint) != digest:
        raise ValueError(f"Unexpected checkpoint for {name}")
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("Capture requires the assigned A100")
    root.mkdir(parents=True, exist_ok=False)
    model = SSDLite(cfg) if name == "ssdlite" else Candidate(name, cfg)
    blank = np.zeros((cfg.height, cfg.width, 3), dtype=np.uint8)
    for _ in range(5):
        model.predict(blank)
    if model.device != "cuda" or model.precision != "fp32":
        raise RuntimeError("Unexpected device or precision during warmup")
    clips = {}
    video_sha = None
    if stress:
        with TemporaryDirectory(dir=root) as tmp:
            video = Path(tmp) / "stress.avi"
            truth, labels = replay(video, seqs, fps, 60)
            video_sha = sha(video)
            folder = root / "stress"
            folder.mkdir()
            raw = folder / "raw.jsonl"
            with closing(open_video(video)) as images:
                count = observations(images, model, raw, labels)
            if count != len(truth):
                raise RuntimeError("Incomplete stress replay")
            truth_path = folder / "truth.jsonl"
            save(truth_path, truth)
            clips["stress"] = dict(
                frames=count, label=None, raw_sha256=sha(raw), truth_sha256=sha(truth_path)
            )
            print(f"Captured {name} stress {count}", flush=True)
    for seq in [] if stress else seqs:
        folder = root / seq.name
        folder.mkdir()
        raw = folder / "raw.jsonl"
        count = observations(seq.images(), model, raw)
        if count != len(seq.truth):
            raise RuntimeError(f"Incomplete detector capture on {seq.name}")
        truth = folder / "truth.jsonl"
        save(
            truth,
            [
                dict(frame=i, tracks=[dict(id=k, box=b) for k, b in gt.items()])
                for i, gt in enumerate(seq.truth)
            ],
        )
        clips[seq.name] = dict(
            frames=count,
            label=seq.label,
            source_sha256=seq.digest,
            raw_sha256=sha(raw),
            truth_sha256=sha(truth),
        )
        print(f"Captured {name} {seq.name} {count}", flush=True)
    write(
        root / "manifest.json",
        dict(
            environment=doctor(),
            model=name,
            checkpoint_sha256=digest,
            fps=fps,
            inputs={seq.name: seq.digest for seq in seqs},
            replay_sha256=video_sha,
            precision="fp32",
            confidence=cfg.confidence,
            command=sys.argv,
            clips=clips,
            tf32=dict(
                matmul=torch.backends.cuda.matmul.allow_tf32, cudnn=torch.backends.cudnn.allow_tf32
            ),
            files={
                str(f): sha(f)
                for f in (
                    DEV,
                    Path(__file__),
                    Path("scripts/detector_pilot.py"),
                    Path("src/perceptloop/inference.py"),
                )
            },
        ),
    )


def replay_clip(raw, label, fps, tracker):
    for i, line in enumerate(raw):
        row = json.loads(line)
        if row["frame"] != i:
            raise ValueError("Detector frames must be contiguous")
        detections = [
            Detection(tuple(d["box"]), d["label"], d["confidence"]) for d in row["detections"]
        ]
        tracks = tracker.update(i / fps, detections)
        target = row.get("label", label)
        yield dict(frame=i, tracks=[dict(id=t.id, box=t.box) for t in tracks if t.label == target])


def run_replay(root, variant, output=None):
    manifest = json.loads((root / "manifest.json").read_text())
    output = output or root / variant
    output.mkdir()
    files = {}
    for name, info in manifest["clips"].items():
        raw = root / name / "raw.jsonl"
        if sha(raw) != info["raw_sha256"]:
            raise ValueError(f"Changed detector observations for {name}")
        tracker = Tracker(**VARIANTS[variant])
        with raw.open() as stream:
            rows = list(replay_clip(stream, info["label"], manifest["fps"], tracker))
        if len(rows) != info["frames"]:
            raise ValueError(f"Incomplete replay for {name}")
        path = output / f"{name}.jsonl"
        save(path, rows)
        files[path.name] = sha(path)
    write(
        output / "manifest.json",
        dict(
            files=files, tracker=sha(Path("src/perceptloop/tracking.py")), options=VARIANTS[variant]
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("capture", "replay"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default=Path(".cache/datasets/davis-phase2/DAVIS"))
    parser.add_argument("--model", choices=MODELS, default="fasterrcnn")
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="replay")
    parser.add_argument("--output", type=Path, help="Write the replay to a separate directory")
    parser.add_argument(
        "--stress", action="store_true", help="Use the multi-object development replay"
    )
    args = parser.parse_args()
    if args.stage == "capture":
        capture(args.root, args.data, args.model, args.stress)
    else:
        run_replay(args.root, args.variant, args.output)


if __name__ == "__main__":
    main()
