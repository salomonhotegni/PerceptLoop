"""Local diagnostic for the 11-frame crossing in OpenCV 4.11.0 vtest.avi."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from perceptloop.core import settings
from perceptloop.inference import SSDLite
from perceptloop.tracking import Tracker

# Approximate hand annotations, in crop coordinates. Include occluded extents.
BOXES = [
    ((51, 22, 86, 103), (160, 16, 199, 102)),
    ((66, 21, 89, 105), (150, 16, 192, 101)),
    ((71, 23, 99, 108), (143, 15, 186, 101)),
    ((76, 26, 116, 111), (138, 11, 172, 95)),
    ((89, 26, 117, 111), (122, 11, 165, 94)),
    ((101, 26, 124, 111), (118, 11, 157, 94)),
    ((105, 29, 150, 111), (107, 8, 144, 90)),
    ((110, 29, 153, 112), (99, 6, 137, 89)),
    ((123, 29, 153, 112), (89, 6, 129, 89)),
    ((137, 29, 159, 115), (82, 5, 123, 89)),
    ((138, 30, 176, 115), (78, 3, 115, 87)),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.video.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf"
        ):
            raise ValueError("Expected OpenCV 4.11.0 vtest.avi")
    detector = SSDLite(settings("local_4gb"))
    args.output.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(args.video))
    trackers = {k: Tracker() for k in ("full", "crop")}
    rows = {k: [] for k in ("truth", "full", "crop")}
    try:
        for index in range(124 + len(BOXES)):
            ok, image = cap.read()
            if not ok:
                raise RuntimeError("Missing video frame")
            if index < 124:
                continue
            i = index - 124
            rows["truth"].append(
                dict(frame=i, tracks=[dict(id=j, box=b) for j, b in enumerate(BOXES[i])])
            )
            for name, tracker in trackers.items():
                x, y = (488, 196) if name == "full" else (0, 0)
                view = image if name == "full" else image[196:336, 488:736]
                detections = [d for d in detector.predict(view) if d.label == "person"]
                tracks = tracker.update(i / cap.get(cv2.CAP_PROP_FPS), detections)
                output = []
                for s in tracks:
                    lft, top, right, bottom = s.box
                    if 0 <= (lft + right) / 2 - x < 248 and 0 <= (top + bottom) / 2 - y < 140:
                        output.append(dict(id=s.id, box=(lft - x, top - y, right - x, bottom - y)))
                rows[name].append(dict(frame=i, tracks=output))
    finally:
        cap.release()
    for name, frames in rows.items():
        with (args.output / f"{name}.jsonl").open("x") as f:
            for row in frames:
                f.write(json.dumps(row) + "\n")
        print(name, detector.device, [len(r["tracks"]) for r in frames])


if __name__ == "__main__":
    main()
