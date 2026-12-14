"""Sparse forward/backward optical flow in original-frame pixel coordinates."""

from dataclasses import dataclass

import cv2
import numpy as np

from .core import Image

Shift = tuple[float, float]
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Motion:
    camera: Shift | None
    local: dict[int, Shift]
    points: int


def thumbnail(image: Image) -> Image:
    h, w = image.shape[:2]
    scale = min(1.0, 384 / max(w, h))
    return cv2.cvtColor(
        cv2.resize(
            image,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        ),
        cv2.COLOR_BGR2GRAY,
    )


def consensus(delta: np.ndarray, minimum: int) -> Shift | None:
    if len(delta) < minimum:
        return None
    center = np.median(delta, axis=0)
    good = np.linalg.norm(delta - center, axis=1) <= 2.0
    if good.sum() < max(minimum, 0.6 * len(delta)):
        return None
    x, y = np.median(delta[good], axis=0)
    return float(x), float(y)


def estimate(
    previous: Image, current: Image, shape: tuple[int, int], boxes: dict[int, Box]
) -> Motion:
    empty = Motion(None, {}, 0)
    if previous.shape != current.shape or min(current.shape) < 16 or not boxes:
        return empty
    points = cv2.goodFeaturesToTrack(previous, 240, 0.01, 5, blockSize=5)
    if points is None:
        return empty
    end, ok, err = cv2.calcOpticalFlowPyrLK(
        previous, current, points, None, winSize=(15, 15), maxLevel=2
    )
    back, valid, _ = cv2.calcOpticalFlowPyrLK(
        current, previous, end, None, winSize=(15, 15), maxLevel=2
    )
    h, w = current.shape
    xy = points[:, 0]
    dest = end[:, 0]
    good = (
        (ok[:, 0] == 1)
        & (valid[:, 0] == 1)
        & (err[:, 0] < 24)
        & (np.linalg.norm(back[:, 0] - xy, axis=1) < 1.2)
    )
    good &= (dest[:, 0] >= 0) & (dest[:, 0] < w) & (dest[:, 1] >= 0) & (dest[:, 1] < h)
    delta = (dest - xy)[good]
    sx, sy = shape[1] / w, shape[0] / h
    x, y = xy[good].T
    x, y = x * sx, y * sy
    background = np.ones(len(x), dtype=bool)
    local = {}
    for uid, (left, t, r, b) in boxes.items():
        inside = (left <= x) & (x < r) & (t <= y) & (y < b)
        background &= ~inside
        mx, my = 0.12 * (r - left), 0.12 * (b - t)
        inner = inside & (x >= left + mx) & (x < r - mx) & (y >= t + my) & (y < b - my)
        shift = consensus(delta[inner], 3)
        if shift is not None:
            local[uid] = (shift[0] * sx, shift[1] * sy)
    camera = consensus(delta[background], 12)
    if camera is not None:
        camera = (camera[0] * sx, camera[1] * sy)
    return Motion(camera, local, len(delta))
