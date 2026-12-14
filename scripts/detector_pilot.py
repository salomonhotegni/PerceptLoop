"""Compare three frozen COCO detectors on the Milestone 24 evaluation panel."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

from independent import TARGETS
from study import measure, sha, write

from perceptloop.core import settings
from perceptloop.datasets import davis
from perceptloop.inference import SSDLite, doctor
from perceptloop.statistics import paired_interval

CHECKPOINTS = {
    "ssdlite": (
        "ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
        "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2",
    ),
    "fasterrcnn": (
        "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth",
        "907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5",
    ),
    "ssd300": (
        "ssd300_vgg16_coco-b556d3b4.pth",
        "b556d3b43ab6c3f63d81bfb8835fe8756ac22da664357da100dccf96b6a6b42d",
    ),
}
NATIVE_FASTER_RCNN_CHECKPOINT = (
    "fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth",
    "fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533",
)


class Candidate(SSDLite):
    """Use the production preprocessing, synchronization and box contract."""

    def __init__(self, name, cfg):
        import torch
        from torchvision.models import detection

        self.torch = torch
        self.hybrid = self.adaptive = False
        self.device, self.precision = cfg.device, cfg.precision
        torch.hub.set_dir(os.getenv("PERCEPTLOOP_CACHE", ".cache"))
        if name == "fasterrcnn":
            weights = detection.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1
            model = detection.fasterrcnn_mobilenet_v3_large_320_fpn(
                weights=weights, box_score_thresh=cfg.confidence
            )
        elif name == "fasterrcnn_native":
            weights = detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
            model = detection.fasterrcnn_mobilenet_v3_large_fpn(
                weights=weights, box_score_thresh=cfg.confidence
            )
        else:
            weights = detection.SSD300_VGG16_Weights.COCO_V1
            model = detection.ssd300_vgg16(weights=weights, score_thresh=cfg.confidence)
        self.labels = weights.meta["categories"]
        self.model = model.eval().to(cfg.device)


def sequences(data):
    return [davis(data, name, label, fps=24, ids=ids) for name, (label, ids) in TARGETS.items()]


def run_model(root, data, evaluator, name):
    cfg = settings("local_4gb", device="cuda", precision="fp32", tracking=True, policy="full")
    model = SSDLite(cfg) if name == "ssdlite" else Candidate(name, cfg)
    output = root / name
    output.mkdir()
    measurements = {}
    for seq in sequences(data):
        folder = output / seq.name
        score = folder / "score"
        score.mkdir(parents=True)
        with (score / "truth.jsonl").open("x") as stream:
            for frame, targets in enumerate(seq.truth):
                tracks = [dict(id=target, box=box) for target, box in targets.items()]
                stream.write(json.dumps(dict(frame=frame, tracks=tracks)) + "\n")
        row = measure(seq, model, cfg, folder, "full", warmup=5)
        result = row["report"]
        if not (
            result["initial_device"] == result["device"] == "cuda"
            and result["precision"] == "fp32"
            and result["captured"] == result["processed"] == result["inferred"] == len(seq.paths)
            and result["skipped"]
            == result["dropped"]
            == result["pending"]
            == result["rendered"]
            == 0
        ):
            raise RuntimeError(f"Invalid full detector trial for {name}/{seq.name}")
        measurements[seq.name] = row
    metrics = json.loads(
        subprocess.check_output(
            [str(evaluator), str(Path(__file__).with_name("evaluate.py")), str(output), "--batch"],
            text=True,
        )
    )
    for clip, row in measurements.items():
        row.update(metrics[clip]["full"])
    write(
        output / "results.json",
        dict(
            parameters=sum(parameter.numel() for parameter in model.model.parameters()),
            clips=measurements,
        ),
    )


def summarize(results):
    comparison = {}
    baseline = results["ssdlite"]["clips"]
    for name, model in results.items():
        clips = model["clips"]
        if clips.keys() != baseline.keys() or any(
            row["frames"] != baseline[clip]["frames"] for clip, row in clips.items()
        ):
            raise ValueError("Unmatched detector panels")
        row = dict(
            parameters=model["parameters"],
            frames=sum(r["frames"] for r in clips.values()),
            clip_mean_hota=sum(r["HOTA"] for r in clips.values()) / len(clips),
            clip_mean_idf1=sum(r["IDF1"] for r in clips.values()) / len(clips),
            median_clip_detector_p95_ms=median(
                r["report"]["inference_ms"]["p95"] for r in clips.values()
            ),
            peak_allocated_mib=max(r["vram_mib"] for r in clips.values()),
            paired_hota=paired_interval(
                {clip: r["HOTA"] for clip, r in clips.items()},
                {clip: r["HOTA"] for clip, r in baseline.items()},
                75,
                10000,
            ),
        )
        comparison[name] = row
    for name, row in comparison.items():
        if name == "ssdlite":
            continue
        confidence = row["paired_hota"]
        row["advance"] = (
            confidence["delta"] >= 0.02
            and confidence["low"] > 0
            and row["median_clip_detector_p95_ms"]
            <= 2 * comparison["ssdlite"]["median_clip_detector_p95_ms"]
        )
    return comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--eval-python", type=Path, required=True)
    parser.add_argument("--model", choices=tuple(CHECKPOINTS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.model:
        run_model(args.root, args.data, args.eval_python, args.model)
        return
    cached = Path(os.getenv("PERCEPTLOOP_CACHE", ".cache")) / "checkpoints"
    for name, (file, digest) in CHECKPOINTS.items():
        if sha(cached / file) != digest:
            raise ValueError(f"Unexpected checkpoint for {name}")
    args.root.mkdir(parents=True)
    write(
        args.root / "manifest.json",
        dict(
            environment=doctor(),
            inputs={seq.name: seq.digest for seq in sequences(args.data)},
            targets=TARGETS,
            checkpoints=CHECKPOINTS,
            command=sys.argv,
            source={
                str(path): sha(path)
                for path in (
                    Path(__file__),
                    Path("scripts/independent.py"),
                    Path("scripts/study.py"),
                    Path("src/perceptloop/inference.py"),
                    Path("src/perceptloop/pipeline.py"),
                )
            },
        ),
    )
    results = {}
    for name in CHECKPOINTS:
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--model", name], check=True)
        results[name] = json.loads((args.root / name / "results.json").read_text())
    comparison = summarize(results)
    write(args.root / "summary.json", comparison)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
