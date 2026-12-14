"""Deterministic file-backed churn and cross-session identity checks."""

import argparse
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from study import sha, write
from sustained import check_bounds

from perceptloop.core import settings
from perceptloop.episodes import Episodes
from perceptloop.memory import ObjectMemory
from perceptloop.tracking import Track

BOX = (0, 0, 32, 32)


def exercise(path, fast):
    cfg = settings(
        "cpu",
        fast_retrieval=fast,
        robust_memory=True,
        long_reid_hours=2,
        memory_capacity=32,
        history_capacity=96,
        retention_hours=1,
    )
    events = []
    ids = {}
    snapshots = []
    tick = 0
    tid = 0

    def snapshot(phase):
        state = memory.lifecycle()
        cache = store.view_cache.counters() if fast else None
        check_bounds(state, asdict(cfg), cache)
        if store.db.execute("PRAGMA foreign_key_check").fetchone():
            raise RuntimeError("Dangling evidence")
        snapshots.append(dict(phase=phase, storage=state, cache=cache))

    def enter(i, returning=False):
        nonlocal tick, tid
        tid += 1
        label = ("cup", "dog", "car")[i % 3]
        c = i // 3
        image = np.full((32, 32, 3), [(c // 16) * 64, (c // 4 % 4) * 64, (c % 4) * 64], np.uint8)
        tick += (40, 75, 120)[i % 3]
        for j, confidence in enumerate((0.95,) if returning else (0.95, 0.95, 0.95, 0.45)):
            track = Track(tid, label, BOX, confidence, True, True, 0, 0, 0, BOX)
            memory.update(tick - start, image, [track], True)
            events.extend(memory.last_events)
            oid = memory.links[tid]
            if j == 0:
                if returning:
                    if oid != ids[i] or memory.last_events[-1].get("view_count") != 3:
                        raise RuntimeError("Missed or unsupported history return")
                elif oid in ids.values():
                    raise RuntimeError("False merge on a new arrival")
                ids[i] = oid
            tick += 1
        memory.update(tick - start, image, [], True)
        events.extend(memory.last_events)

    with patch("perceptloop.memory.time", new=lambda: 1800000000 + tick):
        for batch in range(6):
            with closing(Episodes(path, create=True)) as store:
                memory = ObjectMemory(store, cfg)
                start = tick
                if batch:
                    enter(batch * 16 - 1, True)
                for i in range(batch * 16, (batch + 1) * 16):
                    enter(i)
                    if i % 4 == 2:
                        enter(i - 1, True)
                snapshot(f"session {batch + 1}")
                if (
                    batch >= 2
                    and store.db.execute("SELECT 1 FROM objects WHERE id=?", (ids[0],)).fetchone()
                ):
                    raise RuntimeError("Oldest object still present")
                if batch == 5:
                    if not store.forget(ids[95]):
                        raise RuntimeError("Object missing before forget")
                    snapshot("forget")
                    enter(95)
                    snapshot("reenroll")
                    tick += 3601
                    memory.update(tick - start, np.zeros((32, 32, 3), np.uint8), [], True)
                    snapshot("expired")
                    state = snapshots[-1]["storage"]
                    if any(state[k] for k in ("objects", "events", "views")) or (
                        fast and store.view_cache.bank.any()
                    ):
                        raise RuntimeError("Expired state survived")
                    if store.db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                        raise RuntimeError("Database check failed")
    return dict(events=events, snapshots=snapshots, elapsed_source_s=tick)


def compare(root):
    with TemporaryDirectory(dir=root) as tmp:
        scalar = exercise(Path(tmp) / "scalar.sqlite", False)
        fast = exercise(Path(tmp) / "fast.sqlite", True)
    if scalar["events"] != fast["events"] or any(
        a["storage"] != b["storage"]
        for a, b in zip(scalar["snapshots"], fast["snapshots"], strict=True)
    ):
        raise RuntimeError("Memory lifecycle mismatch")
    return dict(
        script=sha(Path(__file__)),
        identical_events=len(fast["events"]),
        returns=sum(e["kind"] == "long_return" for e in fast["events"]),
        **fast,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    result = compare(root)
    write(root / "lifecycle.json", result)
    print(result["identical_events"], result["returns"])
