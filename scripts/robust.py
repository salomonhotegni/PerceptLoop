"""Frozen 6 Hz feature ablations on a custom DAVIS holdout."""

import argparse
import json
from pathlib import Path

from report import build
from study import panel, sha, write
from train_value import REMOVE

from perceptloop.core import settings
from perceptloop.datasets import davis
from perceptloop.inference import SSDLite, doctor
from perceptloop.statistics import paired_interval, summarize


def compare(rows, policies, spec):
    def interval(a, b):
        return paired_interval(a, b, spec["seed"], spec["bootstrap"])

    results = {}
    for k in policies:
        scores = {n: r[k]["HOTA"] for n, r in rows.items()}
        uniform = {n: r[r[k]["matched"]]["HOTA"] for n, r in rows.items()}
        if any(r[k]["calls"] != r[r[k]["matched"]]["calls"] for r in rows.values()):
            raise ValueError("Unmatched budget")
        results[k] = dict(
            vs_linear=interval(scores, {n: r["selected"]["HOTA"] for n, r in rows.items()}),
            vs_timer=interval(scores, {n: r["timer"]["HOTA"] for n, r in rows.items()}),
            vs_uniform=interval(scores, uniform),
        )
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    p.add_argument("--eval-python", type=Path, required=True)
    args = p.parse_args()
    root = args.root
    meta = json.loads((root / "manifest.json").read_text())
    spec = meta["spec"]
    if spec["train"].keys() & spec["holdout"].keys():
        raise ValueError("Overlapping holdout")
    seqs = [
        davis(args.data, n, label, fps=spec["fps"], ids=tuple(spec["ids"].get(n, [1])))
        for n, label in spec["holdout"].items()
    ]
    inputs = {s.name: s.digest for s in seqs}
    if len(set(inputs.values()) | set(meta["inputs"].values())) != len(inputs) + len(
        meta["inputs"]
    ):
        raise ValueError("Duplicate input")
    models = {}
    configs = {}
    for variant in REMOVE:
        path = root / ("model.json" if variant == "linear" else f"{variant}.json")
        d = json.loads(path.read_text())
        if d["variant"] != variant or d["training"] != meta["training"]:
            raise ValueError("Model mismatch")
        k = "selected" if variant == "linear" else variant
        models[k] = dict(sha=sha(path), rmse=d["held_clip_rmse"])
        configs[k] = settings(
            "local_4gb",
            device=meta["device"],
            tracking=True,
            policy="learned",
            value_model=str(path),
            budget_hz=6,
        )
    detector = SSDLite(configs["selected"])
    checkpoint = (
        Path(detector.torch.hub.get_dir())
        / "checkpoints"
        / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
    )
    if detector.device != meta["device"] or sha(checkpoint) != meta["checkpoint"]:
        raise RuntimeError("Device or detector changed")
    out = root / "study"
    out.mkdir()
    write(
        out / "manifest.json",
        dict(
            environment=doctor(),
            device=meta["device"],
            inputs=inputs,
            models=models,
            spec=spec,
            files={
                str(f): sha(f)
                for d in ("scripts", "src/perceptloop")
                for f in Path(d).rglob("*.py")
            },
        ),
    )
    rows = panel(out, "val", seqs, configs, detector, spec, args.eval_python, match_all=True)
    for k, c in configs.items():
        if sha(Path(c.value_model)) != models[k]["sha"]:
            raise ValueError("Model changed")
    comparisons = compare(rows, configs, spec)
    primary = {n: {k: r[k] for k in [*configs, "uniform"]} for n, r in rows.items()}
    write(
        out / "summary.json",
        dict(
            val=summarize(primary),
            paired=dict(HOTA=comparisons["selected"]["vs_uniform"]),
            ablations=comparisons,
            models=models,
        ),
    )
    print(build(out))


if __name__ == "__main__":
    main()
