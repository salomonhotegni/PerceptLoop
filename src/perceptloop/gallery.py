"""Bounded optional appearance prototypes. The caller owns the transaction."""

import sqlite3

import numpy as np

from .core import Settings

TABLE = """CREATE TABLE appearance_samples(
 object_id INTEGER NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
 slot INTEGER NOT NULL, descriptor BLOB NOT NULL, confidence REAL NOT NULL,
 support INTEGER NOT NULL, updated REAL NOT NULL, expires REAL NOT NULL,
 PRIMARY KEY(object_id,slot))"""


class Gallery:
    def __init__(self, db: sqlite3.Connection, cfg: Settings, width: int) -> None:
        self.db = db
        self.size = cfg.gallery_size
        self.lifetime = cfg.retention_hours * 3600
        schema = db.execute(
            "SELECT sql FROM sqlite_master WHERE name='appearance_samples'"
        ).fetchone()
        if schema:
            if (
                schema[0] != TABLE
                or db.execute(
                    "SELECT 1 FROM appearance_samples WHERE length(descriptor)<>? LIMIT 1", (width,)
                ).fetchone()
            ):
                raise ValueError("Incompatible appearance gallery")
        elif self.size:
            db.execute(TABLE)
        self.exists = bool(schema or self.size)
        if self.size:
            with db:
                db.execute("DELETE FROM appearance_samples WHERE slot>=?", (self.size,))

    def purge(self, now: float) -> None:
        if self.exists:
            self.db.execute("DELETE FROM appearance_samples WHERE expires<=?", (now,))

    def samples(self, oid: int, now: float) -> list[sqlite3.Row]:
        if not self.size:
            return []
        return self.db.execute(
            "SELECT * FROM appearance_samples WHERE object_id=? AND expires>? ORDER BY slot",
            (oid, now),
        ).fetchall()

    @staticmethod
    def score(vector: np.ndarray, samples: list[sqlite3.Row], confidence: float) -> float:
        # One vote per object. Low quality cannot be hidden by high cosine similarity.
        return max(
            (
                min(1.0, float(vector @ np.frombuffer(s["descriptor"], dtype="<f4")))
                - 0.12 * (1 - min(confidence, s["confidence"]))
                for s in samples
            ),
            default=-1.0,
        )

    def learn(self, oid: int, vector: np.ndarray, confidence: float, now: float) -> None:
        if not self.size or confidence < 0.65:
            return
        samples = self.samples(oid, now)
        support = 1
        used = {s["slot"] for s in samples}
        free = next((i for i in range(self.size) if i not in used), None)
        if samples:
            scores = [float(vector @ np.frombuffer(s["descriptor"], dtype="<f4")) for s in samples]
            nearest = samples[int(np.argmax(scores))]
            if max(scores) >= 0.97:
                # A normalized, confidence-weighted running mean with capped inertia.
                support = min(8, nearest["support"] + 1)
                weight = confidence / (confidence + (support - 1) * nearest["confidence"])
                vector = weight * vector + (1 - weight) * np.frombuffer(
                    nearest["descriptor"], dtype="<f4"
                )
                vector = vector / np.linalg.norm(vector)
                confidence = weight * confidence + (1 - weight) * nearest["confidence"]
                free = nearest["slot"]
            elif max(scores) < 0.45:
                return
            elif free is None:
                # Old, poorly supported views give way first.
                victim = min(
                    samples,
                    key=lambda s: (
                        s["confidence"]
                        + 0.025 * s["support"]
                        - (now - s["updated"]) / self.lifetime,
                        s["updated"],
                    ),
                )
                free = victim["slot"]
        self.db.execute(
            """INSERT OR REPLACE INTO appearance_samples
            (object_id,slot,descriptor,confidence,support,updated,expires)
            VALUES(?,?,?,?,?,?,?)""",
            (
                oid,
                free,
                vector.astype("<f4").tobytes(),
                confidence,
                support,
                now,
                now + self.lifetime,
            ),
        )
