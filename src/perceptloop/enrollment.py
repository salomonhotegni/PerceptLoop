"""Bounded high-quality color observations for conservative long-gap recovery."""

import sqlite3

import numpy as np

from .core import Settings

LIMIT = 16
TABLE = """CREATE TABLE identity_views(
 object_id INTEGER NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
 slot INTEGER NOT NULL CHECK(slot BETWEEN 0 AND 15),
 session TEXT NOT NULL, source_s REAL NOT NULL, updated REAL NOT NULL,
 expires REAL NOT NULL, confidence REAL NOT NULL CHECK(confidence BETWEEN 0.75 AND 1),
 vector BLOB NOT NULL CHECK(length(vector)=256),
 PRIMARY KEY(object_id,slot), UNIQUE(object_id,session,source_s))"""


class Enrollment:
    def __init__(self, db: sqlite3.Connection, cfg: Settings, session: str) -> None:
        self.db = db
        self.cfg = cfg
        self.session = session
        row = db.execute("SELECT sql FROM sqlite_master WHERE name='identity_views'").fetchone()
        if row and row[0] != TABLE:
            raise ValueError("Incompatible identity view schema")
        self.exists = bool(row)

    def initialize(self) -> None:
        if self.cfg.robust_memory and not self.exists:
            self.db.execute(TABLE)
            self.exists = True

    def purge(self, now: float) -> None:
        if self.exists:
            self.db.execute("DELETE FROM identity_views WHERE expires<=?", (now,))

    def learn(self, oid: int, vector: np.ndarray, confidence: float, t: float, now: float) -> None:
        if not self.cfg.robust_memory or not 0.75 <= confidence <= 1:
            return
        rows = self.db.execute(
            "SELECT * FROM identity_views WHERE object_id=? AND expires>? ORDER BY slot", (oid, now)
        ).fetchall()
        if any(r["session"] == self.session and r["source_s"] == t for r in rows):
            return
        used = {r["slot"] for r in rows}
        slot = next((i for i in range(LIMIT) if i not in used), None)
        if slot is None:
            # Drop the weaker member of the most redundant pair, including the new view.
            bank = np.stack([np.frombuffer(r["vector"], dtype="<f4") for r in rows] + [vector])
            similarity = bank @ bank.T
            np.fill_diagonal(similarity, -1)
            i, j = divmod(int(similarity.argmax()), len(bank))
            quality = [(r["confidence"], r["updated"]) for r in rows] + [(confidence, now)]
            victim = min((i, j), key=quality.__getitem__)
            if victim == LIMIT:
                return
            slot = rows[victim]["slot"]
        self.db.execute(
            "INSERT OR REPLACE INTO identity_views VALUES(?,?,?,?,?,?,?,?)",
            (
                oid,
                slot,
                self.session,
                t,
                now,
                now + self.cfg.retention_hours * 3600,
                confidence,
                vector.astype("<f4").tobytes(),
            ),
        )

    def scores(self, oid: int, query: np.ndarray, t: float, now: float) -> list[float]:
        rows = self.db.execute(
            "SELECT vector,session,source_s,updated FROM identity_views WHERE object_id=? AND expires>? ",
            (oid, now),
        )
        scores = []
        for row in rows:
            age = t - row["source_s"] if row["session"] == self.session else now - row["updated"]
            if self.cfg.reid_seconds < age <= 3600 * self.cfg.long_reid_hours:
                value = float(query @ np.frombuffer(row["vector"], dtype="<f4"))
                if 0 <= value <= 1.00001:
                    scores.append(min(value, 1.0))
        return sorted(scores, reverse=True)


def corroborated(
    views: dict[int, list[float]], matches: list[tuple[float, int]]
) -> tuple[int, float, float] | None:
    """Require a strong pair and a clear lead over every other object's best evidence."""
    ranking = sorted(((s[0], oid) for oid, s in views.items() if s), reverse=True)
    if not ranking:
        return None
    best, oid = ranking[0]
    scores = views[oid]
    if len(scores) < 3 or best < 0.96 or scores[1] < 0.94:
        return None
    if any(key != oid and best - score < 0.12 for score, key in ranking + matches):
        return None
    return oid, best, scores[1]
