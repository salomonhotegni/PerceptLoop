"""Camera motion between frames, for carrying the place of an object that is out of sight."""

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from .core import Image
from .flow import thumbnail

POINTS = 240
MIN_POINTS = 12
MIN_SHARE = 0.4  # Of the points must agree on one motion.
STILL = 1.0  # Thumbnail pixels that no corner may exceed while the camera counts as still.

Place = tuple[float, float, float, float]


@dataclass(frozen=True)
class Move:
    """A shift, rotation and zoom in original-frame pixels: x' = ax - by + dx, y' = bx + ay + dy."""

    a: float
    b: float
    dx: float
    dy: float

    @property
    def zoom(self) -> float:
        return hypot(self.a, self.b)

    def point(self, x: float, y: float) -> tuple[float, float]:
        return self.a * x - self.b * y + self.dx, self.b * x + self.a * y + self.dy

    def box(self, box: Place) -> Place:
        """The box around the moved center. It stays upright and changes size with the zoom."""
        x, y = self.point((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        w, h = (box[2] - box[0]) * self.zoom / 2, (box[3] - box[1]) * self.zoom / 2
        return x - w, y - h, x + w, y + h


class Camera:
    """Compares each frame with a reference, replaced only once the view has moved.

    A still camera therefore gathers no drift, and a slow pan is not missed.
    """

    def __init__(self) -> None:
        self.reference: Image | None = None
        self.points: np.ndarray | None = None
        self.size: tuple[int, int] | None = None

    def _refer(self, gray: Image, size: tuple[int, int]) -> None:
        self.reference, self.size = gray, size
        self.points = (
            cv2.goodFeaturesToTrack(gray, POINTS, 0.01, 5, blockSize=5)
            if min(gray.shape) >= 16
            else None
        )

    def _fit(self, gray: Image) -> np.ndarray | None:
        """Motion of most points since the reference, in thumbnail pixels."""
        if self.points is None or len(self.points) < MIN_POINTS:
            return None
        flow = dict(winSize=(15, 15), maxLevel=3)
        there, ok, _ = cv2.calcOpticalFlowPyrLK(self.reference, gray, self.points, None, **flow)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, self.reference, there, None, **flow)
        good = (ok[:, 0] == 1) & (valid[:, 0] == 1)
        good &= np.linalg.norm((back - self.points)[:, 0], axis=1) < 1
        if good.sum() < MIN_POINTS:
            return None
        matrix, agree = cv2.estimateAffinePartial2D(
            self.points[good], there[good], ransacReprojThreshold=1.5, maxIters=500
        )
        if matrix is None or agree.sum() < MIN_POINTS or agree.mean() < MIN_SHARE:
            return None
        return matrix

    def update(self, image: Image) -> Move | None:
        """The move since the last one reported, or None if the view is still or unclear."""
        gray, size = thumbnail(image), image.shape[:2]
        if self.reference is None or self.size != size:
            self._refer(gray, size)
            return None
        matrix = self._fit(gray)
        if matrix is None:
            self._refer(gray, size)
            return None
        h, w = gray.shape
        corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], dtype=float)
        if np.linalg.norm(corners @ matrix.T - corners[:, :2], axis=1).max() <= STILL:
            return None
        self._refer(gray, size)
        scale = max(size) / max(h, w)
        a, b = matrix[0, 0], matrix[1, 0]
        return Move(float(a), float(b), float(matrix[0, 2] * scale), float(matrix[1, 2] * scale))
