"""Recent views of each object, for recognizing it when it returns within a session.

Views live in process memory only. They hold color statistics, never a crop.
"""

import cv2
import numpy as np

from .core import Image
from .tracking import Box

COUNT = 16  # Views kept per object.
BEST = 3  # Views averaged into a score.
LAYOUT = 0.3  # Weight of the color layout against the histogram.


def region(image: Image, box: Box) -> Image | None:
    """The box resized to 32x32, unless it is too small."""
    x, y, r, b = box
    patch = image[max(y, 0) : max(b, 0), max(x, 0) : max(r, 0)]
    if not patch.size or min(patch.shape[:2]) < 6:
        return None
    return cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA)


def view(patch: Image) -> np.ndarray:
    """Hue, saturation and value histogram of a small BGR patch, and its 4x4 color layout."""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    hist = np.sqrt(hist.ravel() / (patch.shape[0] * patch.shape[1]))
    layout = cv2.resize(patch, (4, 4), interpolation=cv2.INTER_AREA).astype("<f4")
    layout = (layout - layout.mean((0, 1))).ravel()
    layout /= max(1.0, float(np.linalg.norm(layout)))
    vector = np.concatenate((hist * (1 - LAYOUT) ** 0.5, layout * LAYOUT**0.5))
    # A plain patch has no layout, so only its histogram counts.
    return (vector / np.linalg.norm(vector)).astype("<f4")


class Looks:
    """What the boxes in one frame show, computed once for the tracker and the memory."""

    def __init__(self, image: Image) -> None:
        self.image = image
        self.patches: dict[Box, Image | None] = {}
        self.views: dict[Box, np.ndarray | None] = {}

    def patch(self, box: Box) -> Image | None:
        if box not in self.patches:
            self.patches[box] = region(self.image, box)
        return self.patches[box]

    def view(self, box: Box) -> np.ndarray | None:
        if box not in self.views:
            small = self.patch(box)
            self.views[box] = None if small is None else view(small)
        return self.views[box]


class Views:
    """Up to COUNT views per object, spread over the time it was seen."""

    def __init__(self) -> None:
        self.kept: dict[int, list[np.ndarray]] = {}
        self.steps: dict[int, tuple[int, int]] = {}  # Object ID -> views offered, stride.
        self.weak: set[int] = set()  # Objects with only an unsure view.
        self.met: dict[int, set[int]] = {}  # Object ID -> others seen at the same time.

    def __contains__(self, oid: int) -> bool:
        return oid in self.kept

    def learn(self, oid: int, vector: np.ndarray, sure: bool = True) -> None:
        """Offer a view. An unsure one counts only until the first sure one."""
        if not sure:
            if oid not in self.kept or oid in self.weak:
                self.kept[oid] = [vector]
                self.weak.add(oid)
            return
        if oid in self.weak:
            self.weak.remove(oid)
            del self.kept[oid]
        kept = self.kept.setdefault(oid, [])
        offered, stride = self.steps.get(oid, (0, 1))
        if offered % stride == 0:
            if len(kept) == COUNT:
                # Keep every second view and take new ones half as often.
                del kept[1::2]
                stride *= 2
            if offered % stride == 0:
                kept.append(vector)
        self.steps[oid] = offered + 1, stride

    def score(self, oid: int, vector: np.ndarray) -> float:
        """Mean similarity to the most similar views, at most 1."""
        scores = np.sort(np.stack(self.kept[oid]) @ vector)[-BEST:]
        return min(1.0, float(scores.mean()))

    def rival(self, oid: int) -> float:
        """Highest similarity to the last view of an object once seen at the same time."""
        others = [self.kept[other][-1] for other in self.met.get(oid, ()) if other in self.kept]
        return max((self.score(oid, vector) for vector in others), default=0.0)

    def meet(self, oids: set[int]) -> None:
        """Note objects of one class seen in one frame. They must be different objects."""
        for oid in oids:
            self.met.setdefault(oid, set()).update(oids - {oid})

    def together(self, a: int, b: int) -> bool:
        return b in self.met.get(a, ())

    def keep(self, oids: set[int]) -> None:
        """Forget the objects that memory no longer holds."""
        gone = (self.kept.keys() | self.met.keys()) - oids
        for oid in gone:
            self.kept.pop(oid, None)
            self.steps.pop(oid, None)
            self.weak.discard(oid)
            for other in self.met.pop(oid, ()):
                self.met[other].discard(oid)
