"""RF-DETR Medium on ONNX Runtime (Apache-2.0, Roboflow, COCO classes).

The steps around the network follow the official predict(): the whole image is stretched to a
square and there is no suppression of overlapping boxes. scripts/export_rfdetr.py makes the file.
"""

import logging

import cv2
import numpy as np

from .core import Detection, Image, Settings
from .yolox import NAMES, OnnxDetector, fetch

URL = "https://github.com/salomonhotegni/PerceptLoop/releases/download/v0.5.0/rfdetr_medium.onnx"
SHA256 = "e4151d97cb44f3c6a68a567686c602311a6a32a6b509719486385917caca893f"
SIZE, TOP_K = 576, 300
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
# The network has one output per original COCO number. These numbers have no class.
UNUSED = (0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83)
COLUMNS = [i for i in range(91) if i not in UNUSED]


def preprocess(image: Image) -> np.ndarray:
    """Normalized RGB. Rounding the resized pixels would shift scores by up to 0.05."""
    resized = cv2.resize(image.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    planes = [(resized[:, :, 2 - i] - 255 * MEAN[i]) / (255 * STD[i]) for i in range(3)]
    return np.stack(planes)[None]


def postprocess(
    boxes: np.ndarray, logits: np.ndarray, shape: tuple[int, int], threshold: float
) -> list[tuple[tuple[int, int, int, int], int, float]]:
    """Rows of box, class index and score, best first."""
    scores = 1 / (1 + np.exp(-logits[:, COLUMNS]))
    query, label = np.nonzero(scores > threshold)
    found = scores[query, label]
    order = np.argsort(-found, kind="stable")[:TOP_K]
    center, half = boxes[query[order], :2], boxes[query[order], 2:] / 2
    limit = np.array([shape[1], shape[0]] * 2)
    corners = np.clip(np.hstack([center - half, center + half]) * limit, 0, limit)
    return [
        (tuple(int(v) for v in np.rint(box)), int(label[i]), float(found[i]))
        for box, i in zip(corners, order, strict=True)
    ]


class RFDETR(OnnxDetector):
    title, feed = "RF-DETR", "input"

    def __init__(self, cfg: Settings) -> None:
        super().__init__(cfg)
        if self.device == "cpu":
            logging.warning("RF-DETR is slow on a CPU. YOLOX-S is made for that: --backend yolox-s")

    def _model(self) -> bytes:
        return fetch(URL, "rfdetr", SHA256)

    def predict(self, image: Image) -> list[Detection]:
        boxes, logits = self._infer(preprocess(image))
        rows = postprocess(boxes, logits, image.shape[:2], self.confidence)
        return [Detection(box, NAMES[label], score) for box, label, score in rows]
