"""CPU-only stress check for one unmatched arrival among same-class objects."""

import argparse
from contextlib import closing
from pathlib import Path
from time import perf_counter, time

import numpy as np
from study import sha, write

from perceptloop.core import settings
from perceptloop.enrollment import LIMIT
from perceptloop.episodes import Episodes
from perceptloop.memory import ObjectMemory
from perceptloop.tracking import Track

BOX = (0, 0, 32, 32)
IMAGE = np.zeros((32, 32, 3), np.uint8)


def trial(size):
    rows = []
    cfg = settings("cpu", long_reid_hours=2, robust_memory=True)
    with closing(Episodes(None, create=True)) as original:
        memory = ObjectMemory(original, cfg)
        now = time() - 3600
        with original.db:
            for i in range(size):
                s = Track(i + 1, "cup", BOX, 0.95, True, True, 0, 0, 0, BOX)
                oid = None
                for j in range(LIMIT):
                    v = np.zeros(64, dtype="<f4")
                    v[(i + j) % 63 + 1] = 1.0
                    oid = original.observe(oid, s, j, now + j, v.tobytes(), "seen", None, cfg)
                    memory.enrollment.learn(oid, v, 0.95, j, now + j)
        for rep in range(13):
            for robust in (True, False) if rep % 2 else (False, True):
                with closing(Episodes(None, create=True)) as db:
                    original.db.backup(db.db)
                    m = ObjectMemory(db, settings("cpu", long_reid_hours=2, robust_memory=robust))
                    s = Track(1, "cup", BOX, 0.95, True, True, 0, 0, 0, BOX)
                    start = perf_counter()
                    m.update(0, IMAGE, [s], True)
                    ms = (perf_counter() - start) * 1000
                    if m.links.get(1) != size + 1 or m.events["long_return"]:
                        raise RuntimeError("Unexpected merge")
                    if rep:
                        rows.append(dict(size=size, robust=robust, ms=ms))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = []
    for n in (1, 32, 128, 512):
        rows.extend(trial(n))
        for mode in (False, True):
            print(
                n,
                mode,
                np.percentile(
                    [r["ms"] for r in rows if r["robust"] == mode and r["size"] == n], [50, 95]
                ),
                flush=True,
            )
    write(args.root / "cost.json", dict(script=sha(Path(__file__)), rows=rows))
