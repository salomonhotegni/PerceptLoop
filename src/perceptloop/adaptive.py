"""Lazy verification with one expiring SSDLite reference per object."""

import sqlite3
from collections import Counter
from collections.abc import Callable

import numpy as np

from .core import Settings
from .scheduling import Load

Feature = bytes | Callable[[], bytes | None] | None
TABLE = """CREATE TABLE deep_anchors(
 object_id INTEGER PRIMARY KEY REFERENCES objects(id) ON DELETE CASCADE,
 vector BLOB NOT NULL CHECK(length(vector)=2688),
 confidence REAL NOT NULL, updated REAL NOT NULL, expires REAL NOT NULL)"""


class Anchors:
    def __init__(self, db: sqlite3.Connection, cfg: Settings, events: Counter[str]) -> None:
        self.db = db
        self.cfg = cfg
        self.events = events
        self.remaining = 0
        row = db.execute("SELECT sql FROM sqlite_master WHERE name='deep_anchors'").fetchone()
        if row and row[0] != TABLE:
            raise ValueError("Incompatible deep anchor schema")
        self.exists = bool(row)
        self.enabled = cfg.appearance == "adaptive"

    def initialize(self) -> None:
        if self.enabled and not self.exists:
            self.db.execute(TABLE)
            self.exists = True

    def begin(self, load: Load) -> None:
        pressured = (
            load.queue_fraction >= 0.5
            or (load.free_mib is not None and load.free_mib < self.cfg.min_free_mib)
            or (load.gpu_pct is not None and load.gpu_pct >= 95)
        )
        self.remaining = 0 if pressured else self.cfg.embedding_budget

    def purge(self, now: float) -> None:
        if self.exists:
            self.db.execute("DELETE FROM deep_anchors WHERE expires<=?", (now,))

    def _pool(self, feature: Feature) -> np.ndarray | None:
        if not self.remaining:
            self.events["deep_deferred"] += 1
            return None
        if feature is not None:
            self.remaining -= 1
            self.events["deep_requested"] += 1
            data = feature() if callable(feature) else feature
            if data is not None and len(data) == 2688:
                v = np.frombuffer(data, dtype="<f4")
                if abs(float(v @ v) - 1) < 0.001:
                    return v
        self.events["deep_unavailable"] += 1
        return None

    def seed(self, oid: int, confidence: float, now: float, feature: Feature) -> None:
        if (
            confidence < 0.75
            or self.db.execute(
                "SELECT 1 FROM deep_anchors WHERE object_id=? AND expires>?", (oid, now)
            ).fetchone()
        ):
            return
        v = self._pool(feature)
        if v is not None:
            self.db.execute(
                "INSERT OR REPLACE INTO deep_anchors VALUES(?,?,?,?,?)",
                (oid, v.tobytes(), confidence, now, now + self.cfg.retention_hours * 3600),
            )
            self.events["deep_seeded"] += 1

    def verify(self, ids: list[int], now: float, feature: Feature) -> int | None:
        # Never break a tie when evidence for a competitor is missing.
        if len(ids) > 8:
            self.events["deep_crowded"] += 1
            return None
        references = []
        for oid in ids:
            row = self.db.execute(
                "SELECT vector FROM deep_anchors WHERE object_id=? AND expires>? AND confidence>=0.75",
                (oid, now),
            ).fetchone()
            if row is None:
                self.events["deep_unavailable"] += 1
                return None
            references.append(np.frombuffer(row[0], dtype="<f4"))
        query = self._pool(feature)
        if query is None:
            return None
        self.events["deep_checked"] += 1
        scores = sorted(
            ((float(query @ v), oid) for v, oid in zip(references, ids, strict=True)), reverse=True
        )
        best, oid = scores[0]
        if best >= 0.91 and (len(scores) == 1 or best - scores[1][0] >= 0.08):
            self.events["deep_verified"] += 1
            return oid
        self.events["deep_rejected"] += 1
        return None
