"""Export RF-DETR Medium to the ONNX file that perceptloop.rfdetr downloads.

The rfdetr package downloads the official weights and exports them. This removes the local file
paths that PyTorch leaves in the graph, adds the source and license, and checks the outputs
against the PyTorch model. The weights do not change.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

METADATA = {
    "source": "RF-DETR Medium, Apache-2.0, Copyright (c) 2025 Roboflow",
    "changes": "Converted to ONNX with rfdetr 1.14.0. Debug text removed. Weights unchanged.",
    "model": "rfdetr",
}


def clean(model) -> None:
    """Remove debug text, which holds local paths, and add the metadata."""
    model.doc_string = model.graph.doc_string = ""
    for item in (*model.graph.node, *model.graph.input, *model.graph.output):
        item.doc_string = ""
    for item in model.graph.initializer:
        item.doc_string = ""
    del model.graph.value_info[:]
    for key, value in METADATA.items():
        item = model.metadata_props.add()
        item.key, item.value = key, value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="new .onnx file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")

    import onnx
    import onnxruntime
    import torch
    from rfdetr import RFDETRMedium

    detector = RFDETRMedium(device="cpu")
    with tempfile.TemporaryDirectory() as folder:
        model = onnx.load(str(detector.export(output_dir=folder, format="onnx")))
    clean(model)
    onnx.checker.check_model(model)
    data = model.SerializeToString()
    for path in (Path.home(), Path.cwd(), Path(tempfile.gettempdir()), Path(torch.__file__).parent):
        if len(path.parts) > 1 and str(path).encode() in data:
            raise SystemExit(f"The file still holds the local path {path}")

    size = detector.model_config.resolution
    pixels = np.random.default_rng(0).normal(size=(1, 3, size, size)).astype(np.float32)
    session = onnxruntime.InferenceSession(data, providers=["CPUExecutionProvider"])
    boxes, logits = session.run(["dets", "labels"], {"input": pixels})
    with torch.no_grad():
        want = detector.model.model.eval()(torch.from_numpy(pixels))
    worst = {
        "box": float(np.abs(boxes - want["pred_boxes"].numpy()).max()),
        "score": float(
            np.abs(
                torch.from_numpy(logits).sigmoid().numpy() - want["pred_logits"].sigmoid().numpy()
            ).max()
        ),
    }
    if max(worst.values()) > 0.01:
        raise SystemExit(f"The exported model differs from the original: {worst}")
    args.output.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    print(json.dumps({"sha256": digest, "bytes": len(data), "largest_difference": worst}))


if __name__ == "__main__":
    main()
