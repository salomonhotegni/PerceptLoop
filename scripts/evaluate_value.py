"""Evaluate the frozen predictor on new sequences at three budgets."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from independent import TARGETS
from report import build
from study import panel, sha, validate, write

from perceptloop.core import settings
from perceptloop.datasets import davis
from perceptloop.inference import SSDLite, doctor
from perceptloop.statistics import paired_interval, summarize


def budget_summary(val, spec, hz, independent):
    comparisons = {}
    controls = ["uniform", "fixed", "resource"] + (["timer"] if independent else [])
    for control in controls:
        comparisons[control] = {}
        for metric in ("HOTA", "IDF1", "call_fraction", "cost_ms_per_s", "p95_ms"):
            a, b = ({n: v[key][metric] for n, v in val.items()} for key in ("selected", control))
            comparisons[control][metric] = paired_interval(a, b, spec["seed"], spec["bootstrap"])
    gate = {}
    if independent and hz == 6:
        learned = sum(row["selected"]["calls"] for row in val.values())
        timed = sum(row["timer"]["calls"] for row in val.values())
        gate = dict(
            uniform_calls_match=all(
                row["selected"]["calls"] == row["uniform"]["calls"] for row in val.values()
            ),
            uniform_hota_gain=comparisons["uniform"]["HOTA"]["low"] > 0,
            timer_hota_gain=comparisons["timer"]["HOTA"]["low"] > 0,
            timer_call_budget=learned <= 1.05 * timed,
            timer_idf1=comparisons["timer"]["IDF1"]["delta"] >= -0.01,
        )
    # Additional uniform controls target individual call counts and may only
    # occur on some clips. They remain in val.json for per-clip analysis.
    primary = {
        clip: {name: row[name] for name in ("selected", *controls)} for clip, row in val.items()
    }
    return dict(
        val=summarize(primary),
        paired=comparisons["uniform"],
        comparisons=comparisons,
        hz=hz,
        interval=round(spec["fps"] / hz),
        gate=gate,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--eval-python", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    p.add_argument("--independent", action="store_true", help="Use the frozen Milestone 24 targets")
    args = p.parse_args()
    root = args.root
    meta = json.loads((root / "manifest.json").read_text())
    spec = meta["spec"]
    validate(spec, args.data)
    if args.independent:
        if TARGETS.keys() & (spec["train"].keys() | spec["val"].keys()):
            raise ValueError("The independent panel overlaps the earlier split")
        spec = spec | dict(
            val={name: label for name, (label, _) in TARGETS.items()},
            ids={name: ids for name, (_, ids) in TARGETS.items()},
        )
    path = root / "model.json"
    if json.loads(path.read_text())["training"] != meta["training"]:
        raise ValueError("Wrong predictor for this study")
    seqs = [
        davis(args.data, n, label, fps=spec["fps"], ids=tuple(spec["ids"].get(n, [1])))
        for n, label in spec["val"].items()
    ]
    inputs = {s.name: s.digest for s in seqs}
    if len(set(inputs.values()) | set(meta["inputs"].values())) != len(inputs) + len(
        meta["inputs"]
    ):
        raise ValueError("Duplicate sequence")
    cfg = settings("local_4gb", device=meta["device"], tracking=True)
    detector = SSDLite(cfg)
    if detector.device != cfg.device:
        raise RuntimeError("Device fallback")
    checkpoint = (
        Path(detector.torch.hub.get_dir())
        / "checkpoints"
        / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
    )
    if sha(checkpoint) != meta["checkpoint"]:
        raise RuntimeError("Checkpoint changed")
    frozen = sha(path)
    timer = root / "timer.json"
    timer_sha = None
    if args.independent:
        timer_model = json.loads(timer.read_text())
        if timer_model["variant"] != "timer" or timer_model["training"] != meta["training"]:
            raise ValueError("Wrong timer control for this study")
        timer_sha = sha(timer)
    files = {str(f): sha(f) for d in ("scripts", "src/perceptloop") for f in Path(d).rglob("*.py")}
    for hz in spec["budgets"]:
        folder = root / f"{hz}hz"
        folder.mkdir()
        base = replace(cfg, budget_hz=hz)
        configs = dict(
            fixed=replace(base, policy="fixed", interval=round(spec["fps"] / hz)),
            resource=replace(base, policy="resource"),
            selected=replace(base, policy="learned", value_model=str(path)),
        )
        if args.independent:
            configs["timer"] = replace(configs["selected"], value_model=str(timer))
        write(
            folder / "manifest.json",
            dict(
                environment=doctor(),
                device=cfg.device,
                model=frozen,
                inputs=inputs,
                files=files,
                spec=spec,
                independent=args.independent,
                timer=timer_sha,
            ),
        )
        val = panel(
            folder,
            "val",
            seqs,
            configs,
            detector,
            spec,
            args.eval_python,
            match_all=args.independent,
        )
        if sha(path) != frozen or (timer_sha and sha(timer) != timer_sha):
            raise RuntimeError("Predictor changed")
        write(folder / "summary.json", budget_summary(val, spec, hz, args.independent))
        print(build(folder), flush=True)
    print(build(root))


if __name__ == "__main__":
    main()
