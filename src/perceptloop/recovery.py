"""Causal selection of a single optional crop per scheduled full frame."""

import cv2
import numpy as np

from .core import Image, Settings
from .crop_ranker import CropRanker
from .inference import recovery_box
from .memory import ObjectMemory
from .scheduling import Load
from .tracking import Box, Tracker


def square(image: Image, target: Box) -> Box | None:
    h, w = image.shape[:2]
    side = min(h, w)
    x, y, r, b = target
    if r <= 0 or b <= 0 or x >= w or y >= h or r - x > side or b - y > side:
        return None
    left = max(0, min(w - side, (x + r - side) // 2))
    top = max(0, min(h - side, (y + b - side) // 2))
    return left, top, left + side, top + side


def motion_target(previous: Image, current: Image, shape: tuple[int, int]) -> Box | None:
    changed = cv2.absdiff(previous, current) > 20
    if changed.mean() > 0.35:
        return None
    tiles = changed.reshape(9, 6, 16, 6).sum(axis=(1, 3))
    if tiles.max() < 14:
        return None
    # Choose the strongest neighborhood and center on its changed pixels.
    mass = cv2.boxFilter(
        tiles.astype(np.float32), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    row, col = divmod(int(mass.argmax()), 16)
    y0, x0 = max(0, row - 1) * 6, max(0, col - 1) * 6
    ys, xs = np.where(changed[y0 : (row + 2) * 6, x0 : (col + 2) * 6])
    h, w = shape
    x = int((x0 + xs.mean() + 0.5) * w / 96)
    y = int((y0 + ys.mean() + 0.5) * h / 54)
    return x, y, x + 1, y + 1


class RecoveryPlanner:
    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.ranker = CropRanker.load(cfg.crop_model) if cfg.crop_model else None
        self.proposal: Box | None = None
        self.previous: Image | None = None
        self.shape: tuple[int, int] | None = None
        # Quarter-pass credits, enough for an initial probe and confirmation.
        self.credit = 8

    def choose(
        self,
        image: Image,
        t: float,
        tracker: Tracker | None,
        memory: ObjectMemory | None,
        load: Load,
        cost_ms: float,
    ) -> tuple[Box | None, str]:
        self.proposal = None
        cfg = self.cfg
        center = recovery_box(image)
        if center is None:
            return None, "geometry"
        if (
            load.busy
            or load.queue_fraction >= 0.5
            or (load.free_mib is not None and load.free_mib < cfg.min_free_mib)
            or (load.gpu_pct is not None and load.gpu_pct >= 95)
        ):
            return None, "pressure"
        if cfg.recovery:
            return center, "center"
        if not cfg.selective_recovery:
            return None, "disabled"
        if (
            cfg.async_inference
            and not cfg.deadline_aware
            and load.age_ms + 2 * cost_ms >= cfg.deadline_ms
        ):
            return None, "deadline"
        current = cv2.cvtColor(
            cv2.resize(image, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
        )
        previous = self.previous if self.shape == image.shape[:2] else None
        self.previous, self.shape = current, image.shape[:2]
        self.credit = min(8, self.credit + 1)
        if self.credit < 4:
            return None, "budget"
        box = None
        reason = "stable"
        if memory and cfg.ablate != "memory":
            mismatch = memory.mismatch_box(image, tracker.projected_boxes(t) if tracker else None)
            if mismatch is not None:
                box = square(image, mismatch)
                reason = "memory_mismatch"
        if box is None and tracker and cfg.ablate != "uncertainty":
            target = tracker.recovery_target(t, cfg.uncertainty)
            if target:
                reason, region = target
                box = square(image, region)
        if box is None and previous is None:
            box, reason = center, "initial_probe"
        if box is None and previous is not None and cfg.ablate not in ("motion", "local"):
            region = motion_target(previous, current, image.shape[:2])
            if region:
                box, reason = square(image, region), "local_motion"
        if box is None:
            return None, "stable"
        self.proposal = box
        if self.ranker:
            box = self.ranker.select(image.shape[:2], current, previous, box)
        self.credit -= 4
        return box, reason
