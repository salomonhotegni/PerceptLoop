"""Offline annotated inputs. Keep labels out of the scheduler and track updates."""

import configparser
import csv
import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .core import Image
from .tracking import Box

Truth = dict[int, Box]


@dataclass(frozen=True)
class Sequence:
    name: str
    label: str
    fps: float
    paths: tuple[Path, ...]
    truth: tuple[Truth, ...]
    digest: str

    def __post_init__(self) -> None:
        if not self.paths or len(self.paths) != len(self.truth) or not any(self.truth):
            raise ValueError(f"{self.name}: empty or misaligned sequence")
        if not 0 < self.fps <= 1000 or not self.label:
            raise ValueError("Invalid source rate or label")

    def images(self) -> Iterator[Image]:
        shape = None
        for p in self.paths:
            image = cv2.imread(str(p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None or (shape is not None and image.shape != shape):
                raise ValueError(f"Undecodable frame or resolution change at {p}")
            shape = image.shape
            yield image


def digest(paths: tuple[Path, ...]) -> str:
    h = hashlib.sha256()
    for path in paths:
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def davis(
    root: Path, name: str, label: str, *, fps: float, ids: tuple[int, ...] = (1,)
) -> Sequence:
    """Map palette indices to tight half-open xyxy boxes. Unknown 255 is void."""
    from PIL import Image as PILImage

    base = root / "JPEGImages" / "480p" / name
    masks = root / "Annotations" / "480p" / name
    paths = tuple(sorted(base.glob("*.jpg")))
    annotations = tuple(sorted(masks.glob("*.png")))
    if len(paths) != len(annotations) or not ids or not all(0 < i < 255 for i in ids):
        raise ValueError("Invalid DAVIS annotations or instance IDs")
    truth = []
    for i, (frame, mask) in enumerate(zip(paths, annotations, strict=True)):
        if frame.stem != f"{i:05d}" or mask.stem != frame.stem:
            raise ValueError("Noncontiguous DAVIS sequence")
        with PILImage.open(mask) as png, PILImage.open(frame) as jpg:
            if png.mode not in ("P", "L") or png.size != jpg.size:
                raise ValueError(f"Invalid indexed mask: {mask}")
            data = np.asarray(png)
        row = {}
        for uid in ids:
            x, y, w, h = cv2.boundingRect((data == uid).astype(np.uint8))
            if w and h:
                row[uid] = (x, y, x + w, y + h)
        truth.append(row)
    return Sequence(name, label, fps, paths, tuple(truth), digest(paths + annotations))


def mot(root: Path, label: str, *, class_id: int = 1) -> Sequence:
    """Read MOTChallenge-style seqinfo.ini, image folder and scored GT rows."""
    info = configparser.ConfigParser(interpolation=None)
    meta = root / "seqinfo.ini"
    info.read(meta, encoding="utf-8-sig")
    s = info["Sequence"]
    count = s.getint("seqLength")
    directory = (root / s["imDir"]).resolve()
    ext = s["imExt"]
    if not directory.is_relative_to(root.resolve()) or ext.lower() not in (".jpg", ".png", ".jpeg"):
        raise ValueError("Invalid MOT frame directory or extension")
    paths = tuple(directory / f"{i:06d}{ext}" for i in range(1, count + 1))
    gt = root / "gt" / "gt.txt"
    truth: list[Truth] = [{} for _ in paths]
    with gt.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 8:
                raise ValueError("Expected MOT ground truth including a class column")
            idx, uid = map(int, row[:2])
            if not float(row[6]) or int(row[7]) != class_id:
                continue
            x, y, w, h = map(float, row[2:6])
            if not 1 <= idx <= count or uid < 1 or uid in truth[idx - 1] or min(w, h) <= 0:
                raise ValueError("Invalid MOT frame, identity or box")
            box = (round(x) - 1, round(y) - 1, round(x + w) - 1, round(y + h) - 1)
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError("Empty MOT box")
            truth[idx - 1][uid] = box
    return Sequence(
        root.name, label, s.getfloat("frameRate"), paths, tuple(truth), digest(paths + (meta, gt))
    )
