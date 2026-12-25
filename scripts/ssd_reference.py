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


def suppress(boxes: np.ndarray, scores: np.ndarray, overlap: float = NMS_IOU) -> list[int]:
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
            order = list(rest[~(joint / (area[i] + area[rest] - joint) > overlap)])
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


def parse_tiles(text: str) -> list[tuple[int, float, float]]:
    """Rows such as "4,7@0.3-0.9" as columns, top and bottom."""
    rows = []
    for part in text.split(","):
        columns, _, band = part.partition("@")
        top, bottom = map(float, band.split("-")) if band else (0.0, 1.0)
        rows.append((int(columns), top, bottom))
    return rows


def tile_boxes(shape: tuple[int, int], rows: list[tuple[int, float, float]]) -> list[tuple]:
    """The full frame, then each row of tiles. Neighbors overlap by a quarter of their width."""
    h, w = shape

    def nearest(x: float) -> int:
        return int(np.floor(x + 0.5))

    result = [(0, 0, w, h)]
    for columns, top, bottom in rows:
        size = w / (1 + (columns - 1) * 0.75)
        for i in range(columns):
            left = i * size * 0.75
            box = nearest(left), nearest(top * h), min(w, nearest(left + size)), nearest(bottom * h)
            result.append(box)
    return result


def merge_tiles(found: list[list[tuple]], tiles: list[tuple], shape: tuple[int, int]) -> list:
    """Move (box, label, score) rows to frame coordinates and drop cut-off or repeated boxes."""
    h, w = shape
    rows = []
    for tile, results in zip(tiles, found, strict=True):
        left, top, right, bottom = tile
        x, y = 0.02 * (right - left), 0.02 * (bottom - top)
        for (a, b, c, d), label, score in results:
            inside = (left == 0 or a > x) and (top == 0 or b > y)
            inside &= right == w or c < right - left - x
            inside &= bottom == h or d < bottom - top - y
            if inside:
                rows.append(((a + left, b + top, c + left, d + top), label, score))
    rows.sort(key=lambda r: -r[2])
    kept: list = []
    for row in rows:
        (a, b, c, d), label, _ = row
        for (p, q, r, s), other, _ in kept:
            width, height = min(c, r) - max(a, p), min(d, s) - max(b, q)
            if label != other or width <= 0 or height <= 0:
                continue
            shared, one, two = width * height, (c - a) * (d - b), (r - p) * (s - q)
            if shared > 0.55 * (one + two - shared) or shared > 0.6 * min(one, two):
                break
        else:
            kept.append(row)
    return kept
