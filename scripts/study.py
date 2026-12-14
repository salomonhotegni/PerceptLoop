"""Run a split-locked local DAVIS study using the production offline pipeline."""

import argparse
import hashlib
import itertools
import json
import random
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml
from budgets import Uniform

from perceptloop.core import Settings, settings
from perceptloop.datasets import Sequence, davis
from perceptloop.inference import SSDLite, doctor
from perceptloop.pipeline import run
from perceptloop.statistics import choose, paired_interval, summarize
from perceptloop.streaming import OfflineFrames


def write(path: Path, data: object) -> None:
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(spec: dict, root: Path) -> None:
    train, val = set(spec["train"]), set(spec["val"])
    if not train or len(val) < 2 or train & val:
        raise ValueError("Require disjoint splits with at least two validation sequences")
    for split in ("train", "val"):
        official = (root / "ImageSets" / "2017" / f"{split}.txt").read_text().splitlines()
        if not set(spec[split]).issubset(official):
            raise ValueError(f"Unknown sequence or incorrect split: {split}")


def measure(
    seq: Sequence,
    model: SSDLite,
    cfg: Settings,
    folder: Path,
    name: str,
    warmup: int,
    count: int | None = None,
) -> dict:
    trace = folder / f"{name}.jsonl"
    n = len(seq.paths)
    if model.device == "cuda":
        model.torch.cuda.reset_peak_memory_stats()
    r = run(
        OfflineFrames(seq.images(), seq.fps),
        cfg,
        model,
        offline=True,
        headless=True,
        warmup=warmup,
        trace=trace,
        scheduler=Uniform(cfg, count, n) if count else None,
    )
    if (
        r["device"] != cfg.device
        or r["processed"] != n
        or r["dropped"]
        or (count and count != r["inferred"])
    ):
        raise RuntimeError(f"Incomplete or invalid trial: {seq.name}/{name}")
    with trace.open() as f, (folder / "score" / trace.name).open("x") as out:
        for line in f:
            row = json.loads(line)
            tracks = [
                dict(id=t["id"], box=t["box"]) for t in row["tracks"] if t["label"] == seq.label
            ]
            out.write(json.dumps(dict(frame=row["frame"], tracks=tracks)) + "\n")
    return dict(
        config=asdict(cfg),
        control_count=count,
        frames=n,
        calls=r["inferred"],
        call_fraction=r["inferred"] / n,
        cost_ms_per_s=r["detector_ms"] * seq.fps / n,
        p95_ms=r["end_to_end_ms"]["p95"],
        rss_mib=r["resources"]["peak_sampled_rss_mib"],
        vram_mib=r["gpu"].get("peak_allocated_mib", 0.0),
        report=r,
        trace_sha256=sha(trace),
    )


def panel(
    root: Path,
    split: str,
    seqs: list[Sequence],
    configs: dict[str, Settings],
    model: SSDLite,
    spec: dict,
    evaluator: Path,
    match_all: bool = False,
) -> dict:
    rows = {}
    rng = random.Random(spec["seed"])
    for seq in seqs:
        name = seq.name
        folder = root / split / name
        score = folder / "score"
        score.mkdir(parents=True)
        with (score / "truth.jsonl").open("x") as f:
            for i, gt in enumerate(seq.truth):
                f.write(
                    json.dumps(dict(frame=i, tracks=[dict(id=k, box=b) for k, b in gt.items()]))
                    + "\n"
                )
        rows[name] = {}
        order = list(configs)
        rng.shuffle(order)
        for policy in order:
            rows[name][policy] = measure(
                seq, model, configs[policy], folder, policy, spec["warmup"]
            )
        if split == "val":
            rows[name]["uniform"] = measure(
                seq,
                model,
                configs["selected"],
                folder,
                "uniform",
                spec["warmup"],
                rows[name]["selected"]["calls"],
            )
            if match_all:
                counts = {rows[name]["selected"]["calls"]: "uniform"}
                for policy, cfg in configs.items():
                    calls = rows[name][policy]["calls"]
                    if calls not in counts:
                        key = f"uniform_{calls}"
                        rows[name][key] = measure(
                            seq, model, cfg, folder, key, spec["warmup"], calls
                        )
                        counts[calls] = key
                    rows[name][policy]["matched"] = counts[calls]
        write(folder / "measurements.json", rows[name])
        print(split, name, {k: v["calls"] for k, v in rows[name].items()}, flush=True)
    metrics = json.loads(
        subprocess.check_output(
            [
                str(evaluator),
                str(Path(__file__).with_name("evaluate.py")),
                str(root / split),
                "--batch",
            ],
            text=True,
        )
    )
    for name, trials in rows.items():
        for policy, row in trials.items():
            row.update(metrics[name][policy])
    write(root / f"{split}.json", rows)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    p.add_argument("--config", type=Path, default=Path("configs/experiments/davis.yaml"))
    p.add_argument("--eval-python", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    root = args.output
    spec = yaml.safe_load(args.config.read_text())
    validate(spec, args.data)
    np.random.seed(spec["seed"])
    base = settings(
        "local_4gb",
        device=args.device,
        tracking=True,
        policy="resource",
        budget_hz=spec["budget_hz"],
    )
    grid = spec["grid"]
    candidates = {
        f"grid-{i}": replace(base, uncertainty=u, motion_threshold=m)
        for i, (u, m) in enumerate(itertools.product(grid["uncertainty"], grid["motion_threshold"]))
    }
    seqs = {
        split: [davis(args.data, n, label, fps=spec["fps"]) for n, label in spec[split].items()]
        for split in ("train", "val")
    }
    hashes = {s.name: s.digest for group in seqs.values() for s in group}
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Duplicate sequence contents")

    def versions(executable):
        return json.loads(
            subprocess.check_output(
                [str(executable), "-m", "pip", "list", "--format=json"], text=True
            )
        )

    packages = dict(core=versions(sys.executable), eval=versions(args.eval_python))
    model = SSDLite(base)
    if model.device != args.device:
        raise RuntimeError("Requested device unavailable")
    model.torch.manual_seed(spec["seed"])
    checkpoint = (
        Path(model.torch.hub.get_dir())
        / "checkpoints"
        / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
    )
    root.mkdir(parents=True, exist_ok=False)
    write(
        root / "manifest.json",
        dict(
            version=1,
            started=datetime.now(UTC).isoformat(),
            spec=spec,
            environment=doctor(),
            packages=packages,
            checkpoint_sha256=sha(checkpoint),
            inputs=hashes,
            files={
                str(f): sha(f)
                for path in ("src/perceptloop", "scripts")
                for f in Path(path).rglob("*.py")
            },
            candidates={k: asdict(c) for k, c in candidates.items()},
        ),
    )
    train = summarize(
        panel(root, "train", seqs["train"], candidates, model, spec, args.eval_python)
    )
    winner = choose(train, spec["penalty"])
    write(
        root / "selection.json",
        dict(winner=winner, train=train, settings=asdict(candidates[winner])),
    )
    configs = {
        k: replace(base, policy=k)
        for k in ("full", "fixed", "motion", "memory", "uncertainty", "resource")
    }
    configs["selected"] = candidates[winner]
    val = panel(root, "val", seqs["val"], configs, model, spec, args.eval_python)
    delta = {}
    for metric in ("HOTA", "IDF1", "call_fraction", "cost_ms_per_s", "p95_ms"):
        a, b = ({n: v[k][metric] for n, v in val.items()} for k in ("selected", "uniform"))
        delta[metric] = paired_interval(a, b, spec["seed"], spec["bootstrap"])
    write(
        root / "summary.json",
        dict(
            winner=winner,
            train=train,
            val=summarize(val),
            paired=delta,
            ended=datetime.now(UTC).isoformat(),
        ),
    )


if __name__ == "__main__":
    main()
