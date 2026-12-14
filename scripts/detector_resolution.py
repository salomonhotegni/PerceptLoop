"""Screen batch-one detector configurations on verified DS4E development clips."""

import argparse
import json
import os
import subprocess
import sys
from itertools import chain
from pathlib import Path
from statistics import mean, median

import numpy as np
from association_study import observations, run_replay
from detector_pilot import CHECKPOINTS, NATIVE_FASTER_RCNN_CHECKPOINT, Candidate
from independent import BOX_ONLY, TARGETS
from realtime import save
from study import sha, write

import perceptloop
from perceptloop.core import settings
from perceptloop.datasets import davis
from perceptloop.inference import SSDLite, doctor
from perceptloop.statistics import paired_interval
from perceptloop.tracking import iou

STUDIES = {
    "resolution": {
        "ssdlite320": ("ssdlite", 320),
        "fasterrcnn320": ("fasterrcnn", 320),
        "fasterrcnn480": ("fasterrcnn", 480),
        "ssdlite480": ("ssdlite", 480),
    },
    "native": {"ssdlite320": ("ssdlite", 320), "fasterrcnn800": ("fasterrcnn_native", 800)},
}
CONTROLS = {"ssdlite480": "ssdlite320", "fasterrcnn480": "fasterrcnn320"}
FPS = 30
GATE = {"hota_gain": 0.02, "hota_interval_low": 0, "p95_ratio": 2, "switch_rate_gain": 0}
SOURCES = (
    Path(__file__),
    Path("scripts/association_study.py"),
    Path("scripts/association_score.py"),
    Path("scripts/detector_pilot.py"),
    Path("scripts/evaluate.py"),
    Path("src/perceptloop/datasets.py"),
    Path("src/perceptloop/inference.py"),
    Path("src/perceptloop/tracking.py"),
    Path("src/perceptloop/statistics.py"),
)
SOURCE_PACKAGE = (Path(__file__).resolve().parents[1] / "src/perceptloop").resolve()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sequences(clips):
    for name, row in clips.items():
        seq = davis(Path(row["data"]), name, row["label"], fps=FPS, ids=tuple(row["ids"]))
        if seq.digest != row["sha256"] or len(seq.paths) != row["frames"]:
            raise ValueError(f"Changed development sequence {name}")
        yield seq


def prepare(root, association, data, species, study):
    panel = Path("configs/experiments/association.yaml")
    transfer = load(association / "protocol.json")
    archived = load(association / "ssdlite/manifest.json")
    cross = load(species / "preflight.json")
    if (
        transfer["panel_sha256"] != sha(panel)
        or transfer["archive_sha256"] != cross["archive_sha256"]
    ):
        raise ValueError("Development input provenance differs")
    import yaml

    clips = {}
    for name, (label, ids) in yaml.safe_load(panel.read_text())["targets"].items():
        clips[name] = dict(
            label=label,
            ids=ids,
            data=str(data),
            frames=transfer["source_frame_counts"][name],
            sha256=archived["inputs"][name],
        )
    for name, row in cross["clips"].items():
        if name in clips:
            raise ValueError(f"Duplicate clip {name}")
        clips[name] = dict(
            label=row["intended_class"],
            ids=row["archived_indices"],
            data=str(species / "data/DAVIS"),
            frames=row["frames"],
            sha256=row["sequence_sha256"],
        )
    if clips.keys() & (TARGETS.keys() | BOX_ONLY.keys()):
        raise ValueError("Development input overlaps frozen evaluation")
    list(sequences(clips))
    arms = STUDIES[study]
    checkpoints = CHECKPOINTS | {"fasterrcnn_native": NATIVE_FASTER_RCNN_CHECKPOINT}
    root.mkdir(parents=True, mode=0o700)
    write(
        root / "protocol.json",
        dict(
            clips=clips,
            study=study,
            arms=arms,
            candidates=[a for a in arms if a not in ("ssdlite320", "fasterrcnn320")],
            fps=FPS,
            precision="fp32",
            confidence=0.4,
            warmup=5,
            gate=GATE,
            checkpoints={m: checkpoints[m] for m, _ in arms.values()},
            commands=[
                sys.argv,
                *([sys.executable, __file__, "capture", str(root), a] for a in arms),
            ],
            source={str(f): sha(f) for f in SOURCES},
        ),
    )


def checked_protocol(root):
    protocol = load(root / "protocol.json")
    if protocol["source"] != {str(f): sha(f) for f in SOURCES}:
        raise ValueError("Source changed since preflight")
    return protocol


def make_detector(name, size, cfg):
    if name == "ssdlite":
        return SSDLite(cfg)
    model = Candidate(name, cfg)
    if name == "fasterrcnn" and size != 320:
        model.model.transform.min_size = (size,)
        model.model.transform.max_size = 864
    return model


def backbone_input(name, size, source_size):
    if name == "ssdlite":
        return [1, 3, size, size]
    cap = {320: 640, 480: 864, 800: 1333}[size]
    scale = min(size / min(source_size), cap / max(source_size))
    # TorchVision truncates resized dimensions and pads to the backbone stride.
    return [1, 3, *(32 * ((int(dim * scale) + 31) // 32) for dim in source_size)]


def capture(root, arm):
    import torch

    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or ("A100 80GB PCIe" not in torch.cuda.get_device_name())
    ):
        raise RuntimeError("The study requires one assigned A100 80 GB PCIe")
    protocol = checked_protocol(root)
    name, size = protocol["arms"][arm]
    file, digest = protocol["checkpoints"][name]
    checkpoint = Path(os.environ["PERCEPTLOOP_CACHE"]) / "checkpoints" / file
    if sha(checkpoint) != digest:
        raise ValueError(f"Changed checkpoint for {name}")
    cfg = settings(
        "local_4gb",
        size=size if name == "ssdlite" else 320,
        device="cuda",
        precision=protocol["precision"],
        policy="full",
    )
    if cfg.confidence != protocol["confidence"]:
        raise ValueError("Changed score floor")
    seqs = list(sequences(protocol["clips"]))
    folder = root / arm
    folder.mkdir()
    model = make_detector(name, size, cfg)
    transform = model.model.transform
    if name == "fasterrcnn_native" and (transform.min_size, transform.max_size) != ((800,), 1333):
        raise ValueError("Unexpected native Faster R-CNN transform settings")
    clips = {}
    for seq in seqs:
        images = seq.images()
        first = next(images)
        shapes = []
        hook = model.model.backbone.register_forward_pre_hook(
            lambda _module, args, shapes=shapes: shapes.append(list(args[0].shape))
        )
        try:
            for _ in range(protocol["warmup"]):
                model.predict(first)
        finally:
            hook.remove()
        if model.device != "cuda" or model.precision != protocol["precision"]:
            raise RuntimeError("Unexpected device or precision during warmup")
        source_size = first.shape[:2]
        expected = backbone_input(name, size, source_size)
        if shapes != [expected] * protocol["warmup"]:
            raise RuntimeError(f"Unexpected backbone input for {arm}/{seq.name}: {shapes}")
        output = folder / seq.name
        output.mkdir()
        raw, truth = output / "raw.jsonl", output / "truth.jsonl"
        torch.cuda.reset_peak_memory_stats()
        count = observations(chain((first,), images), model, raw)
        if count != len(seq.paths):
            raise ValueError(f"Incomplete capture for {arm}/{seq.name}")
        save(
            truth,
            (
                dict(frame=i, tracks=[dict(id=k, box=b) for k, b in boxes.items()])
                for i, boxes in enumerate(seq.truth)
            ),
        )
        clips[seq.name] = dict(
            frames=count,
            label=seq.label,
            source_sha256=seq.digest,
            raw_sha256=sha(raw),
            truth_sha256=sha(truth),
            source_size=source_size,
            backbone_input=shapes[0],
            **model.memory(),
        )
        print(f"{arm} {seq.name} {count} frames", flush=True)
    write(
        folder / "manifest.json",
        dict(
            environment=doctor(),
            runtime_package=str(Path(perceptloop.__file__).resolve().parent),
            model=arm,
            checkpoint_sha256=digest,
            fps=protocol["fps"],
            precision=model.precision,
            device=model.device,
            confidence=cfg.confidence,
            command=sys.argv,
            transform=dict(
                min_size=transform.min_size,
                max_size=transform.max_size,
                fixed_size=transform.fixed_size,
            ),
            tf32=dict(
                matmul=torch.backends.cuda.matmul.allow_tf32, cudnn=torch.backends.cudnn.allow_tf32
            ),
            protocol_sha256=sha(root / "protocol.json"),
            clips=clips,
        ),
    )
    run_replay(folder, "replay")


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def report(root, evaluator):
    protocol = checked_protocol(root)
    results, truth_hashes = {}, {}
    baseline_environment = load(root / "ssdlite320/manifest.json")
    keys = ("python", "opencv", "numpy", "torch", "torchvision", "torch_cuda", "gpu")
    for arm, (name, size) in protocol["arms"].items():
        folder = root / arm
        manifest = load(folder / "manifest.json")
        if (
            manifest["protocol_sha256"] != sha(root / "protocol.json")
            or manifest["checkpoint_sha256"] != protocol["checkpoints"][name][1]
            or manifest["model"] != arm
            or manifest["device"] != "cuda"
            or Path(manifest["runtime_package"]) != SOURCE_PACKAGE
            or manifest["precision"] != protocol["precision"]
            or manifest["confidence"] != protocol["confidence"]
            or manifest["fps"] != protocol["fps"]
            or manifest["tf32"] != baseline_environment["tf32"]
            or any(
                manifest["environment"][key] != baseline_environment["environment"][key]
                for key in keys
            )
            or manifest["clips"].keys() != protocol["clips"].keys()
            or load(folder / "replay/manifest.json")["tracker"]
            != sha(Path("src/perceptloop/tracking.py"))
        ):
            raise ValueError(f"Unmatched capture or replay for {arm}")
        subprocess.run(
            [str(evaluator), str(Path(__file__).with_name("association_score.py")), str(folder)],
            check=True,
        )
        record = load(folder / "replay/score.json")
        detector_p95, bird_errors = {}, {}
        for clip, source in protocol["clips"].items():
            record_info = manifest["clips"][clip]
            truth_hash = record_info["truth_sha256"]
            if (
                record_info["source_sha256"] != source["sha256"]
                or record_info["frames"] != source["frames"]
                or record_info["label"] != source["label"]
                or record_info["backbone_input"]
                != backbone_input(name, size, record_info["source_size"])
                or truth_hashes.setdefault(clip, truth_hash) != truth_hash
            ):
                raise ValueError(f"Changed capture or truth for {arm}/{clip}")
            raw = rows(folder / clip / "raw.jsonl")
            detector_p95[clip] = float(np.percentile([r["service_ms"] for r in raw], 95))
            if source["label"] == "bird":
                bird_errors[clip] = sum(
                    any(
                        d["label"] == "dog"
                        and any(iou(d["box"], t["box"]) >= 0.5 for t in gt["tracks"])
                        for d in row["detections"]
                    )
                    for gt, row in zip(rows(folder / clip / "truth.jsonl"), raw, strict=True)
                )
        if record["totals"]["CLR_TP"] <= 0:
            raise ValueError(f"Identity gate requires matched observations for {arm}")
        results[arm] = dict(
            **record,
            frames=sum(r["frames"] for r in manifest["clips"].values()),
            detector_p95_by_clip=detector_p95,
            median_clip_detector_p95_ms=median(detector_p95.values()),
            peak_allocated_mib=max(r["peak_allocated_mib"] for r in manifest["clips"].values()),
            dog_on_bird_frames=bird_errors,
        )
    hota = {a: {c: r["HOTA"] for c, r in v["clips"].items()} for a, v in results.items()}
    for arm in protocol["candidates"]:
        value = results[arm]
        baseline = results["ssdlite320"]
        interval = paired_interval(hota[arm], hota["ssdlite320"], 75, 10000)
        detector_ratio = (
            value["median_clip_detector_p95_ms"] / baseline["median_clip_detector_p95_ms"]
        )
        switch_increase = value["switches_per_1000_matches"] - baseline["switches_per_1000_matches"]
        gate = protocol["gate"]
        checks = dict(
            hota_gain=interval["delta"] >= gate["hota_gain"],
            hota_interval=interval["low"] > gate["hota_interval_low"],
            detector_p95=detector_ratio <= gate["p95_ratio"],
            identity=switch_increase <= gate["switch_rate_gain"],
        )
        value.update(
            paired_hota_vs_default=interval,
            detector_p95_ratio=detector_ratio,
            checks=checks,
            advance=all(checks.values()),
        )
        if arm in CONTROLS:
            value["hota_gain_vs_native"] = mean(hota[arm].values()) - mean(
                hota[CONTROLS[arm]].values()
            )
    write(root / "summary.json", results)
    print(
        json.dumps(
            {
                arm: {k: v for k, v in result.items() if k not in ("clips", "detector_p95_by_clip")}
                for arm, result in results.items()
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    preflight = stages.add_parser("prepare")
    preflight.add_argument("root", type=Path)
    preflight.add_argument("--association-run", type=Path, required=True)
    preflight.add_argument("--association-data", type=Path, required=True)
    preflight.add_argument("--species-run", type=Path, required=True)
    preflight.add_argument("--study", choices=STUDIES, default="resolution")
    run = stages.add_parser("capture")
    run.add_argument("root", type=Path)
    run.add_argument("arm", choices=sorted({a for arms in STUDIES.values() for a in arms}))
    analysis = stages.add_parser("report")
    analysis.add_argument("root", type=Path)
    analysis.add_argument("--eval-python", type=Path, required=True)
    args = parser.parse_args()
    if Path(perceptloop.__file__).resolve().parent != SOURCE_PACKAGE:
        parser.error("Use the checkout source. Set PYTHONPATH to the project's src directory.")
    if args.stage == "prepare":
        prepare(
            args.root, args.association_run, args.association_data, args.species_run, args.study
        )
    elif args.stage == "capture":
        if args.arm not in checked_protocol(args.root)["arms"]:
            parser.error(f"{args.arm} is not in this run's protocol")
        capture(args.root, args.arm)
    else:
        report(args.root, args.eval_python)


if __name__ == "__main__":
    main()
