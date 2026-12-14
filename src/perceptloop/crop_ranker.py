"""Data-only linear ranking of equally sized recovery windows."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .core import Image
from .tracking import Box

FEATURES = ("centrality", "change", "core_change", "edges", "core_edges", "contrast", "brightness")
SCHEMA = "crop-ridge-v1"


def candidates(shape: tuple[int, int], proposal: Box) -> list[Box]:
    h, w = shape
    side = min(h, w)
    boxes = [proposal]
    for f in (0.5, 0.0, 1.0):
        x, y = int((w - side) * f), int((h - side) * f)
        box = (x, y, x + side, y + side)
        if box not in boxes:
            boxes.append(box)
    return boxes


def features(
    shape: tuple[int, int], current: Image, previous: Image | None, boxes: list[Box]
) -> np.ndarray:
    h, w = shape
    th, tw = current.shape
    changed = (
        cv2.absdiff(current, previous) > 20 if previous is not None else np.zeros_like(current)
    )
    edges = np.abs(cv2.Laplacian(current, cv2.CV_16S)) > 30
    rows = []
    for x, y, r, b in boxes:
        x0, y0 = x * tw // w, y * th // h
        x1, y1 = (r * tw + w - 1) // w, (b * th + h - 1) // h
        dx, dy = (x1 - x0) // 4, (y1 - y0) // 4
        area = np.s_[y0:y1, x0:x1]
        core = np.s_[y0 + dy : y1 - dy, x0 + dx : x1 - dx]
        centrality = 1 - (abs(x + r - w) + abs(y + b - h)) / max(1, abs(w - h))
        rows.append(
            (
                centrality,
                changed[area].mean(),
                changed[core].mean(),
                edges[area].mean(),
                edges[core].mean(),
                current[area].std() / 128,
                current[area].mean() / 255,
            )
        )
    return np.asarray(rows, dtype=np.float64)


@dataclass(frozen=True)
class CropRanker:
    weights: tuple[float, ...]

    @classmethod
    def load(cls, path: str) -> "CropRanker":
        with Path(path).open("rb") as f:
            raw = f.read(4097)
        if len(raw) > 4096:
            raise ValueError("Oversized crop model")
        obj = json.loads(raw)
        if (
            not isinstance(obj, dict)
            or set(obj) != {"schema", "features", "weights"}
            or obj["schema"] != SCHEMA
            or obj["features"] != list(FEATURES)
            or not isinstance(obj["weights"], list)
            or len(obj["weights"]) != len(FEATURES)
            or any(type(w) not in (int, float) or not -100 <= w <= 100 for w in obj["weights"])
        ):
            raise ValueError("Invalid crop model")
        return cls(tuple(obj["weights"]))

    def select(
        self, shape: tuple[int, int], current: Image, previous: Image | None, proposal: Box
    ) -> Box:
        boxes = candidates(shape, proposal)
        scores = features(shape, current, previous, boxes) @ self.weights
        return boxes[int(scores.argmax())]
