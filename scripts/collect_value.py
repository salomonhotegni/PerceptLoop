"""Generate train-only detection gain targets at several rollout rates."""

import argparse
import json
import random
from dataclasses import replace
from pathlib import Path

import cv2
import yaml
from counterfactual import collect
from study import sha, validate, write

from perceptloop.core import settings
from perceptloop.datasets import davis
from perceptloop.inference import SSDLite, doctor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    parser.add_argument(
        "--expand", type=Path, help="Reuse a prior value study and add robust.yaml training clips"
    )
    args = parser.parse_args()
    root = args.root
    config = "robust" if args.expand else "value"
    spec = yaml.safe_load(Path(f"configs/experiments/{config}.yaml").read_text())
    added = spec["train"]
    inputs = {}
    if args.expand:
        prev = json.loads((args.expand / "manifest.json").read_text())
        old = prev["spec"]
        rows = args.expand / "training.jsonl"
        validate(old, args.data)
        if (
            sha(rows) != prev["training"]
            or old["fps"] != spec["fps"]
            or old["budgets"] != spec["budgets"]
            or set(added) & set(old["train"])
            or set(spec["holdout"]) & (set(old["train"]) | set(old["val"]) | set(added))
        ):
            raise ValueError("Incompatible or overlapping expansion")
        spec["train"] = old["train"] | added
        spec["val"] = spec["holdout"]
        validate(dict(train=spec["train"], val=old["val"]), args.data)
        inputs.update(prev["inputs"])
    else:
        validate(spec, args.data)
    rng = random.Random(spec["seed"])
    cfg = settings("local_4gb", device=args.device, tracking=True, policy="resource")
    model = SSDLite(cfg)
    if model.device != cfg.device:
        raise RuntimeError("Device fallback")
    root.mkdir(parents=True)
    path = root / "training.jsonl"
    with path.open("x") as out:
        if args.expand:
            out.write(rows.read_text())
        for name, label in added.items():
            seq = davis(args.data, name, label, fps=spec["fps"])
            inputs[name] = seq.digest
            for _ in range(spec["warmup"]):
                model.predict(cv2.imread(str(seq.paths[0])))
            for hz in spec["budgets"]:
                for sample in collect(seq, model, replace(cfg, budget_hz=hz), rng, hz / seq.fps):
                    out.write(json.dumps(sample | dict(hz=hz), allow_nan=False) + "\n")
            print(name, len(seq.paths), flush=True)
    checkpoint = (
        Path(model.torch.hub.get_dir())
        / "checkpoints"
        / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
    )
    if args.expand and sha(checkpoint) != prev["checkpoint"]:
        raise ValueError("Cannot combine different detectors")
    write(
        root / "manifest.json",
        dict(
            spec=spec,
            inputs=inputs,
            training=sha(path),
            device=args.device,
            environment=doctor(),
            checkpoint=sha(checkpoint),
        ),
    )


if __name__ == "__main__":
    main()
