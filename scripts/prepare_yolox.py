"""Prepare an official YOLOX ONNX file for perceptloop-run.

The Python package does the same in memory. This writes the result to a file and checks that it
matches the original exactly at the original size.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from perceptloop.yolox import SHA256, prepare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="yolox_*.onnx from the YOLOX 0.1.1rc0 release")
    parser.add_argument("output", type=Path, help="new .onnx file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")

    import onnx
    import onnxruntime

    data = args.source.read_bytes()
    names = {digest: name for name, digest in SHA256.items()}
    name = names.get(hashlib.sha256(data).hexdigest())
    if name is None:
        parser.error(f"{args.source} is not a known file of the YOLOX 0.1.1rc0 release")
    size = [d.dim_value for d in onnx.load(args.source).graph.input[0].type.tensor_type.shape.dim]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(prepare(data, name))
    onnx.checker.check_model(str(args.output))

    def run(path: Path, images: np.ndarray) -> np.ndarray:
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return session.run(None, {session.get_inputs()[0].name: images})[0]

    images = np.random.default_rng(0).uniform(0, 255, (2, *size[1:])).astype(np.float32)
    want = np.concatenate([run(args.source, images[i : i + 1]) for i in range(2)])
    error = float(np.abs(run(args.output, images) - want).max())
    wide = run(args.output, np.zeros((1, 3, 384, 1248), np.float32)).shape
    passed = error == 0 and wide == (1, 9828, 85)
    print(json.dumps({"model": name, "max_difference": error, "passed": passed}))
    sys.exit(not passed)


if __name__ == "__main__":
    main()
