"""NumPy reference for the steps around the YOLOX graphs, after the official ONNX demo.

It differs from the demo in three ways: the resized image is not rounded to whole pixel
values, suppression uses the IoU of 0.65 from the YOLOX evaluation settings, and boxes are
clipped to the image and rounded.
"""

import cv2
import numpy as np
from ssd_reference import suppress

from perceptloop.core import Image

NMS_IOU, TOP_K = 0.65, 300


def preprocess(image: Image, size: tuple[int, int]) -> np.ndarray:
    """BGR from 0 to 255 in the top left corner of a gray height x width image."""
    ratio = min(size[0] / image.shape[0], size[1] / image.shape[1])
    h, w = (max(1, int(n * ratio)) for n in image.shape[:2])
    out = np.full((*size, 3), 114, np.float32)
    out[:h, :w] = cv2.resize(image.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return out.transpose(2, 0, 1)[None]


def postprocess(
    output: np.ndarray, size: tuple[int, int], shape: tuple[int, int], threshold: float
) -> list[tuple[tuple[int, int, int, int], int, float]]:
    """Rows of box, class index and score, best first."""
    grids, strides = [], []
    for stride in (8, 16, 32):
        y, x = np.mgrid[: size[0] // stride, : size[1] // stride]
        grids.append(np.stack([x.ravel(), y.ravel()], 1))
        strides.append(np.full((x.size, 1), stride))
    grid, stride = np.concatenate(grids), np.concatenate(strides).astype(np.float32)
    center = (output[:, :2] + grid.astype(np.float32)) * stride
    extent = np.exp(output[:, 2:4]) * stride
    ratio = np.float32(min(size[0] / shape[0], size[1] / shape[1]))
    boxes = np.hstack([center - extent / 2, center + extent / 2]) / ratio
    boxes = np.clip(boxes, 0, np.array([shape[1], shape[0]] * 2, np.float32))
    scores = output[:, 4:5] * output[:, 5:]
    rows = []
    for label in range(scores.shape[1]):
        index = np.flatnonzero(scores[:, label] > threshold)
        index = index[np.argsort(-scores[index, label], kind="stable")][:TOP_K]
        for i in suppress(boxes[index], scores[index, label], NMS_IOU):
            rows.append((boxes[index[i]], label, float(scores[index[i], label])))
    rows.sort(key=lambda r: -r[2])
    return [(tuple(int(v) for v in np.rint(b)), label, s) for b, label, s in rows[:TOP_K]]
