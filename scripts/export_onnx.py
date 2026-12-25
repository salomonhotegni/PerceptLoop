"""Export SSDLite320 to ONNX and check its detections against TorchVision.

The graph takes a batch of normalized 3x320x320 images and returns class scores and boxes in
320-pixel coordinates for every anchor. Resizing and non-maximum suppression stay outside
it, so the same file suits ONNX Runtime and TensorRT.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from ssd_reference import SIZE, postprocess, preprocess
from torch import nn

from perceptloop.core import settings
from perceptloop.inference import SSDLite


class Core(nn.Module):
    """SSDLite without its image transform and post-processing."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        from torchvision.models.detection.image_list import ImageList

        self.backbone, self.head, self.coder = model.backbone, model.head, model.box_coder
        blank = torch.zeros(1, 3, SIZE, SIZE)
        features = list(model.backbone(blank).values())
        anchors = model.anchor_generator(ImageList(blank, [(SIZE, SIZE)]), features)[0]
        self.register_buffer("anchors", anchors)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.head(list(self.backbone(image).values()))
        return out["cls_logits"].softmax(-1), self.decode(out["bbox_regression"])

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """BoxCoder.decode_single for a batch that shares its anchors."""
        low, high = self.anchors[:, :2], self.anchors[:, 2:]
        size = high - low
        center = low + 0.5 * size
        weights = codes.new_tensor(self.coder.weights)
        shift = codes[..., :2] / weights[:2]
        scale = torch.clamp(codes[..., 2:] / weights[2:], max=self.coder.bbox_xform_clip)
        middle = shift * size + center
        half = torch.exp(scale) * size * 0.5
        return torch.cat((middle - half, middle + half), dim=-1)


def match(reference: list, candidate: list) -> dict:
    """Pair each reference row with the nearest unused candidate of the same class."""
    left, box_error, score_error, missing = list(candidate), 0, 0.0, []
    for box, label, score in reference:
        same = [r for r in left if r[1] == label]
        if not same:
            missing.append(score)
            continue
        distance = [max(abs(a - b) for a, b in zip(box, r[0], strict=True)) for r in same]
        best = same[int(np.argmin(distance))]
        left.remove(best)
        box_error = max(box_error, min(distance))
        score_error = max(score_error, abs(score - best[2]))
    unmatched = missing + [r[2] for r in left]
    return {"box_px": box_error, "score": score_error, "unmatched": unmatched}


def free_batch(graph) -> None:
    """Accept any batch size in a graph traced with one image.

    Exporting with dynamic axes instead adds shape arithmetic, which runs on the CPU.
    """
    from onnx import numpy_helper

    constants = {t.name: t for t in graph.graph.initializer}
    for node in graph.graph.node:
        if node.op_type == "Constant":
            constants[node.output[0]] = node.attribute[0].t
    for node in graph.graph.node:
        if node.op_type == "Reshape":
            tensor = constants[node.input[1]]
            shape = numpy_helper.to_array(tensor).copy()
            if shape[0] not in (0, 1):
                raise ValueError(f"{node.name} does not keep the batch dimension")
            shape[0] = 0  # copy the size from the input
            tensor.CopyFrom(numpy_helper.from_array(shape, tensor.name))
    for value in (*graph.graph.input, *graph.graph.output):
        value.type.tensor_type.shape.dim[0].dim_param = "batch"
    del graph.graph.value_info[:]


def export(core: Core, labels: list[str], path: Path) -> None:
    import onnx

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        core,
        (torch.zeros(1, 3, SIZE, SIZE),),
        str(path),
        input_names=["image"],
        output_names=["scores", "boxes"],
        opset_version=17,
        dynamo=False,
    )
    graph = onnx.load(str(path))
    free_batch(graph)
    for key, value in {
        "source": "torchvision SSDLite320_MobileNet_V3_Large_Weights.COCO_V1",
        "input": "RGB, x / 127.5 - 1, bilinear 320x320, NCHW float32",
        "labels": "\n".join(labels),
    }.items():
        item = graph.metadata_props.add()
        item.key, item.value = key, value
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="new .onnx file")
    parser.add_argument("sources", type=Path, nargs="+", help="videos or folders of images")
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--every", type=int, default=1, help="check every Nth frame")
    parser.add_argument("--max-box-px", type=int, default=1)
    parser.add_argument("--max-score", type=float, default=1e-3)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")

    import onnxruntime
    from tracker_parity import frames

    cfg = settings("cpu", device="cpu", confidence=args.confidence)
    detector = SSDLite(cfg)
    with torch.inference_mode():
        export(Core(detector.model).eval(), detector.labels, args.output)
    session = onnxruntime.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])

    report = {
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "onnxruntime": onnxruntime.__version__,
        "torch": torch.__version__,
        "confidence": args.confidence,
        "sources": {},
    }
    failed = False
    for source in args.sources:
        row = {"frames": 0, "detections": 0, "max_box_px": 0, "max_score": 0.0, "unmatched": 0}
        worst = 0.0
        for i, image in enumerate(frames(source)):
            if i % args.every:
                continue
            reference = [
                (d.box, detector.labels.index(d.label), d.confidence)
                for d in detector.predict(image)
            ]
            scores, boxes = session.run(None, {"image": preprocess(image)})
            found = postprocess(scores[0], boxes[0], image.shape[:2], args.confidence)
            diff = match(reference, found)
            row["frames"] += 1
            row["detections"] += len(reference)
            row["max_box_px"] = max(row["max_box_px"], diff["box_px"])
            row["max_score"] = max(row["max_score"], diff["score"])
            row["unmatched"] += len(diff["unmatched"])
            # A score on the threshold may fall on either side of it.
            worst = max([worst, *(s - args.confidence for s in diff["unmatched"])])
        if not row["frames"]:
            parser.error(f"No frames in {source}")
        row["unmatched_max_score_margin"] = worst
        failed |= row["max_box_px"] > args.max_box_px
        failed |= max(row["max_score"], worst) > args.max_score
        report["sources"][str(source)] = row
    report["passed"] = not failed
    print(json.dumps(report, indent=2))
    sys.exit(failed)


if __name__ == "__main__":
    main()
