"""Export SSDLite320 to ONNX and check its detections against TorchVision.

The graph takes a normalized 1x3x320x320 image and returns class scores and boxes in
320-pixel coordinates for every anchor. Resizing and non-maximum suppression stay outside
it, so the same file suits ONNX Runtime and TensorRT.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from perceptloop.core import Image, settings
from perceptloop.inference import SSDLite

SIZE = 320
NMS_IOU, TOP_K = 0.55, 300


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
        boxes = self.coder.decode_single(out["bbox_regression"][0], self.anchors)
        return out["cls_logits"].softmax(-1), boxes[None]


def preprocess(image: Image) -> np.ndarray:
    """RGB in [-1, 1], resized with half-pixel bilinear sampling and no antialiasing."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    rgb = cv2.resize((rgb - 0.5) / 0.5, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    return rgb.transpose(2, 0, 1)[None]


def suppress(boxes: np.ndarray, scores: np.ndarray) -> list[int]:
    order, keep = list(np.argsort(-scores, kind="stable")), []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order:
        i = order.pop(0)
        keep.append(i)
        rest = np.array(order, dtype=int)
        low = np.maximum(boxes[i, :2], boxes[rest, :2])
        high = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        joint = np.prod(np.clip(high - low, 0, None), axis=1)
        order = list(rest[joint / (area[i] + area[rest] - joint) <= NMS_IOU])
    return keep


def postprocess(scores: np.ndarray, boxes: np.ndarray, shape: tuple[int, int], threshold: float):
    """Return (box, class index, score) rows, best first, like torchvision's SSD."""
    boxes = np.clip(boxes, 0, SIZE)
    rows = []
    for label in range(1, scores.shape[1]):
        index = np.flatnonzero(scores[:, label] > threshold)
        index = index[np.argsort(-scores[index, label], kind="stable")][:TOP_K]
        for k in suppress(boxes[index], scores[index, label]):
            rows.append((float(scores[index[k], label]), label, boxes[index[k]]))
    rows.sort(key=lambda r: -r[0])
    scale = np.array([shape[1], shape[0]] * 2, dtype=np.float32) / SIZE
    return [(tuple(np.rint(b * scale).astype(int).tolist()), c, s) for s, c, b in rows[:TOP_K]]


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


def export(core: Core, path: Path) -> None:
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
    for key, value in {
        "source": "torchvision SSDLite320_MobileNet_V3_Large_Weights.COCO_V1",
        "input": "RGB, x / 127.5 - 1, bilinear 320x320, NCHW float32",
    }.items():
        item = graph.metadata_props.add()
        item.key, item.value = key, value
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="new .onnx file")
    parser.add_argument("sources", type=Path, nargs="+", help="videos or folders of JPEG frames")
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
        export(Core(detector.model).eval(), args.output)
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
