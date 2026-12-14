"""Generate a local scripted desk example without a camera or stored images."""

import argparse
from contextlib import closing
from pathlib import Path

import numpy as np

from perceptloop.core import Detection, settings
from perceptloop.episodes import Episodes
from perceptloop.memory import ObjectMemory
from perceptloop.scene import export, query
from perceptloop.tracking import Tracker


def demo(root: Path):
    root.mkdir(parents=True)
    path = root / "desk.sqlite"
    with closing(Episodes(path, create=True)) as db:
        memory = ObjectMemory(db, settings("cpu", long_reid_hours=2))
        tracker = Tracker()
        for i, t in enumerate([0, 0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6, 1.8, 2, 2.2, 3600, 3600.2]):
            image = np.zeros((420, 760, 3), np.uint8)
            cup_y = 150 if i < 4 else 186
            items = [
                ("laptop", (235, 75, 480, 250), (130, 100, 30)),
                ("book", (260, 305, 420, 385), (35, 40, 210)),
                ("cup", (510, cup_y, 580, cup_y + 95), (20, 230, 30)),
            ]
            if i < 6 or i >= 10:
                x = 30 + min(i, 4) * 38 if i < 6 else 608
                items.append(("backpack", (x, 85, x + 135, 290), (210, 60, 30)))
            detections = []
            for label, (x, y, r, b), color in items:
                image[y:b, x:r] = color
                detections.append(Detection((x, y, r, b), label, 0.93))
            tracks = tracker.update(t, detections)
            memory.update(t, image, tracks, True, detections=detections)
    with closing(Episodes(path, readonly=True)) as db:
        export(query(db, limit=100), root / "scene.html")
        print(query(db, question="Where was my backpack last seen?")[0]["nodes"][-1].get("answer"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    demo(p.parse_args().output)
