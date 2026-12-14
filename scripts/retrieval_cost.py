"""Matched single-arrival latency, fresh SQLite copy per trial, CPU only."""

import argparse
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from time import perf_counter, time

import numpy as np
from identity_cost import BOX, IMAGE
from study import sha, write

from perceptloop.core import settings
from perceptloop.enrollment import LIMIT
from perceptloop.episodes import Episodes
from perceptloop.memory import ObjectMemory, descriptor
from perceptloop.tracking import Track

MODES = ("scalar", "cold", "warm")


def seed(store, cfg, size, case):
    memory = ObjectMemory(store, cfg)
    now = time() - 3600
    with store.db:
        for i in range(size):
            track = Track(i + 1, "cup", BOX, 0.95, True, True, 0, 0, 0, BOX)
            oid = None
            for j in range(LIMIT):
                v = np.zeros(64, dtype="<f4")
                near = case == "crowded" or (case == "return" and i == size - 1)
                v[0 if near and j < LIMIT - 1 else (i + j) % 63 + 1] = 1.0
                oid = store.observe(oid, track, j, now + j, v.tobytes(), "seen", None, cfg)
                memory.enrollment.learn(oid, v, 0.95, j, now + j)


def measure(size, case, repeats):
    cfg = settings("cpu", long_reid_hours=2, robust_memory=True)
    records = []
    s = Track(1, "cup", BOX, 0.95, True, True, 0, 0, 0, BOX)
    expected = None
    with closing(Episodes(None, create=True)) as original:
        seed(original, cfg, size, case)
        for rep in range(repeats + 1):
            order = MODES[rep % 3 :] + MODES[: rep % 3]
            for mode in order:
                with closing(Episodes(None, create=True)) as store:
                    original.db.backup(store.db)
                    m = ObjectMemory(store, replace(cfg, fast_retrieval=mode != "scalar"))
                    cache = store.view_cache
                    if mode == "warm":
                        now = time()
                        with cache.synchronize(now):
                            cache.search(
                                list(range(1, size + 1)), descriptor(IMAGE, BOX), 0, now, []
                            )
                    reads = cache.reads if cache else 0
                    start = perf_counter()
                    m.update(0, IMAGE, [s], True)
                    ms = (perf_counter() - start) * 1000
                    if expected is None:
                        expected = m.last_events
                    if m.last_events != expected or m.links.get(1) != (
                        size if case == "return" else size + 1
                    ):
                        raise RuntimeError("Decision mismatch")
                    if cache and cache.reads - reads != (mode == "cold"):
                        raise RuntimeError("Unexpected history reads")
                    if rep:
                        records.append(
                            dict(
                                mode=mode,
                                ms=ms,
                                arrays=cache.nbytes if cache else 0,
                                reads=cache.reads - reads if cache else size,
                            )
                        )
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = []
    for case in ("miss", "return", "crowded"):
        for size in (1, 32, 128, 512) if case != "crowded" else (32, 512):
            records = measure(size, case, 12)
            summary = {
                mode: np.percentile(
                    [r["ms"] for r in records if r["mode"] == mode], [50, 95]
                ).tolist()
                for mode in MODES
            }
            print(case, size, {k: round(v[0], 2) for k, v in summary.items()}, flush=True)
            rows.append(dict(case=case, size=size, summary=summary, records=records))
    write(
        args.root / "cost.json",
        dict(
            files={str(p): sha(p) for p in (Path(__file__), Path("src/perceptloop/retrieval.py"))},
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
