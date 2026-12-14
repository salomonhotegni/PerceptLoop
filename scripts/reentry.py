"""Known-identity diagnostic. Includes a deliberately indistinguishable impostor."""

import json
import tempfile
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from compare import WhiteBoxes

from perceptloop.core import settings
from perceptloop.episodes import Episodes
from perceptloop.pipeline import run

# All colors are bright enough for the deterministic grayscale detector.
G = (0, 255, 0)
Y = (0, 255, 255)
CASES = {
    "same": ([G], G, True),
    "changed_brightness": ([G], (10, 228, 10), True),
    "other_present": ([G, Y], G, True),
    "ambiguous": ([G, G], G, True),
    "novel": ([G], Y, False),
    "lookalike_impostor": ([G], G, False),
}


def fixture(
    path: Path, initial: list[tuple[int, int, int]], returning: tuple[int, int, int]
) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180))
    if not writer.isOpened():
        raise RuntimeError("Missing video encoder")
    try:
        for i in range(40):
            frame = np.zeros((180, 320, 3), np.uint8)
            if i < 10:
                for j, color in enumerate(initial):
                    x = 30 + j * 120
                    frame[30:70, x : x + 40] = color
            elif i >= 30:
                frame[100:140, 240:280] = returning
            writer.write(frame)
    finally:
        writer.release()


def challenge() -> dict:
    results = {}
    tp = fp = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, (initial, returning, same) in CASES.items():
            path = Path(tmp) / f"{name}.avi"
            db = path.with_suffix(".sqlite")
            fixture(path, initial, returning)
            r = run(
                str(path),
                settings("cpu", policy="memory"),
                WhiteBoxes(),
                offline=True,
                headless=True,
                db=db,
            )
            if r["processed"] != 40 or r["dropped"]:
                raise RuntimeError("Incomplete challenge")
            with closing(Episodes(db, readonly=True)) as store:
                history = store.recent(100, history=True)[::-1]
            original = next(e["object_id"] for e in history if e["box"] and e["box"][0] < 80)
            event = next(e for e in history if e["source_s"] >= 3 and e["box"])
            accepted = event["kind"] == "reappeared"
            correct = same and event["object_id"] == original
            tp += int(accepted and correct)
            fp += int(accepted and not correct)
            results[name] = dict(
                event=event["kind"],
                original=original,
                assigned=event["object_id"],
                delay_ms=round((event["source_s"] - 3) * 1000),
                calls=r["inferred"],
            )
    return dict(
        cases=results,
        correct_links=tp,
        false_merges=fp,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / sum(same for _, _, same in CASES.values()),
    )


if __name__ == "__main__":
    print(json.dumps(challenge(), indent=2))
