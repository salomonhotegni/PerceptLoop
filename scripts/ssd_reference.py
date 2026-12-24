"""NumPy reference for the steps around the exported SSDLite graph."""

import cv2
import numpy as np

from perceptloop.core import Image

SIZE = 320
NMS_IOU, TOP_K = 0.55, 300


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
        with np.errstate(invalid="ignore"):  # Like torchvision, keep zero-area pairs (0 / 0).
            order = list(rest[~(joint / (area[i] + area[rest] - joint) > NMS_IOU)])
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
