"""Prepare an official YOLOX ONNX file for perceptloop-run.

The released files accept one image of one size. YOLOX is fully convolutional, so this frees
the batch size, height and width, then adds the class names that the C++ detector reads. The
weights do not change. The result must match the original exactly at the original size.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

# https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0, Apache-2.0
RELEASE = {
    "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d": "nano",
    "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7": "tiny",
    "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063": "s",
    "21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f": "m",
    "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411": "l",
}


def labels() -> list[str]:
    from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights as Weights

    # TorchVision lists the same COCO classes in the same order, with gaps marked N/A.
    names = [n for n in Weights.COCO_V1.meta["categories"] if n not in ("__background__", "N/A")]
    if len(names) != 80:
        raise ValueError("Expected 80 COCO classes")
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="yolox_*.onnx from the YOLOX 0.1.1rc0 release")
    parser.add_argument("output", type=Path, help="new .onnx file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")

    import onnx
    import onnxruntime
    from export_onnx import free_batch

    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    if digest not in RELEASE:
        parser.error(f"{args.source} is not a known file of the YOLOX 0.1.1rc0 release")
    model = onnx.load(str(args.source))
    size = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    free_batch(model)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_param, dims[3].dim_param = "height", "width"
    model.graph.output[0].type.tensor_type.shape.dim[1].dim_param = "anchors"
    for key, value in {
        "source": f"YOLOX-{RELEASE[digest]} 0.1.1rc0, Apache-2.0, Megvii",
        "model": "yolox",
        "input": "BGR, 0 to 255, aspect ratio kept, padded with 114, NCHW float32",
        "labels": "\n".join(labels()),
    }.items():
        item = model.metadata_props.add()
        item.key, item.value = key, value
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))

    def run(path: Path, images: np.ndarray) -> np.ndarray:
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return session.run(None, {session.get_inputs()[0].name: images})[0]

    images = np.random.default_rng(0).uniform(0, 255, (2, *size[1:])).astype(np.float32)
    want = np.concatenate([run(args.source, images[i : i + 1]) for i in range(2)])
    error = float(np.abs(run(args.output, images) - want).max())
    wide = run(args.output, np.zeros((1, 3, 384, 1248), np.float32)).shape
    passed = error == 0 and wide == (1, 9828, 85)
    print(json.dumps({"model": RELEASE[digest], "max_difference": error, "passed": passed}))
    sys.exit(not passed)


if __name__ == "__main__":
    main()
