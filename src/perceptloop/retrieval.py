"""Bounded CPU index for the long-gap color history. SQLite remains authoritative."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

from .core import Settings
from .enrollment import LIMIT, corroborated

Result = tuple[int, float, float, int]


class ViewCache:
    def __init__(self, db: sqlite3.Connection, cfg: Settings, session: str) -> None:
        self.db = db
        self.cfg = cfg
        self.session = session
        self.slots: dict[int, int] = {}
        self.free: list[int] = []
        self.changes = db.total_changes
        self.version = self._version()
        self.last_time = 0.0
        self.hits = self.misses = self.reads = 0
        self.bank = np.empty((0, LIMIT, 64), dtype="<f4")
        self.timestamps = np.empty((0, LIMIT), dtype=np.float64)
        self.local = np.empty((0, LIMIT), dtype=bool)
        self.expiry = np.empty(0, dtype=np.float64)

    def _version(self) -> int:
        return self.db.execute("PRAGMA data_version").fetchone()[0]

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.bank, self.timestamps, self.local, self.expiry))

    def counters(self) -> dict[str, int]:
        return dict(
            hits=self.hits,
            misses=self.misses,
            batch_reads=self.reads,
            objects=len(self.slots),
            array_bytes=self.nbytes,
        )

    def clear(self) -> None:
        self.slots.clear()
        self.free = list(reversed(range(len(self.bank))))
        self.bank.fill(0)
        self.timestamps.fill(np.nan)
        self.local.fill(False)
        self.expiry.fill(np.inf)

    def discard(self, oid: int) -> None:
        slot = self.slots.pop(oid, None)
        if slot is not None:
            self.bank[slot].fill(0)
            self.timestamps[slot].fill(np.nan)
            self.local[slot].fill(False)
            self.expiry[slot] = np.inf
            self.free.append(slot)

    @contextmanager
    def synchronize(self, now: float) -> Iterator[None]:
        """Bracket one managed update, including its commit or rollback."""
        version = self._version()
        if (
            self.changes != self.db.total_changes
            or self.version != version
            or self.db.in_transaction
            or now < self.last_time
        ):
            self.clear()
        elif self.slots and self.expiry.min() <= now:
            for oid, slot in list(self.slots.items()):
                if self.expiry[slot] <= now:
                    self.discard(oid)
        self.version = version
        self.last_time = now
        try:
            yield
        except BaseException:
            self.clear()
            raise
        finally:
            self.changes = self.db.total_changes

    def _grow(self, needed: int) -> None:
        size = min(self.cfg.memory_capacity, max(needed, 16, len(self.bank) * 2))
        old = len(self.bank)
        self.bank = np.concatenate((self.bank, np.zeros((size - old, LIMIT, 64), dtype="<f4")))
        self.timestamps = np.concatenate((self.timestamps, np.full((size - old, LIMIT), np.nan)))
        self.local = np.concatenate((self.local, np.zeros((size - old, LIMIT), dtype=bool)))
        self.expiry = np.concatenate((self.expiry, np.full(size - old, np.inf)))
        self.free.extend(reversed(range(old, size)))

    def _load(self, ids: list[int], now: float) -> None:
        missing = [oid for oid in ids if oid not in self.slots]
        self.hits += len(ids) - len(missing)
        self.misses += len(missing)
        if not missing:
            return
        needed = len(self.slots) + len(missing)
        if needed > self.cfg.memory_capacity:
            keep = set(ids)
            for oid in list(self.slots):
                if oid not in keep:
                    self.discard(oid)
            needed = len(self.slots) + len(missing)
        if needed > len(self.bank):
            self._grow(needed)
        for oid in missing:
            self.slots[oid] = self.free.pop()
        cursor = self.db.cursor()
        cursor.row_factory = None
        for start in range(0, len(missing), 512):
            chunk = missing[start : start + 512]
            marks = ",".join("?" for _ in chunk)
            rows = cursor.execute(
                f"""SELECT object_id,slot,session=?,source_s,updated,expires,vector
                FROM identity_views WHERE expires>? AND object_id IN ({marks})""",
                (self.session, now, *chunk),
            ).fetchall()
            self.reads += 1
            if not rows:
                continue
            index = [self.slots[r[0]] for r in rows]
            slots = [r[1] for r in rows]
            self.bank[index, slots] = np.frombuffer(
                b"".join(r[6] for r in rows), dtype="<f4"
            ).reshape(-1, 64)
            self.timestamps[index, slots] = [r[3] if r[2] else r[4] for r in rows]
            self.local[index, slots] = [r[2] for r in rows]
            np.minimum.at(self.expiry, index, [r[5] for r in rows])

    def search(
        self,
        ids: list[int],
        query: np.ndarray,
        t: float,
        now: float,
        matches: list[tuple[float, int]],
    ) -> Result | None:
        if not ids:
            return None
        self._load(ids, now)
        # Work in blocks so temporary selections do not duplicate the entire bank.
        contenders = {}
        strong = 0
        for start in range(0, len(ids), 512):
            chunk = ids[start : start + 512]
            slots = [self.slots[oid] for oid in chunk]
            sel = (
                slice(slots[0], slots[-1] + 1)
                if slots == list(range(slots[0], slots[0] + len(slots)))
                else slots
            )
            bank = self.bank[sel]
            ages = np.where(self.local[sel], t, now) - self.timestamps[sel]
            eligible = (ages > self.cfg.reid_seconds) & (ages <= 3600 * self.cfg.long_reid_hours)
            # Even the lowest passing winner (.96) cannot be blocked below .84.
            # Leave rounding headroom, then use the exact scalar path for all
            # views of every possible winner or rival, including support counts.
            with np.errstate(invalid="ignore", over="ignore"):
                approx = np.einsum("ijk,k->ij", bank, query)
            possible = eligible & ((approx >= 0.839) | ~np.isfinite(approx))
            for i in np.flatnonzero(possible.any(axis=1)):
                values = [float(query @ v) for v in bank[i, eligible[i]]]
                contenders[chunk[i]] = sorted(
                    (min(1.0, x) for x in values if 0 <= x <= 1.00001), reverse=True
                )
                # Scores are capped at one. Two distinct rivals above .88
                # rule out a .12 lead for any winner, even in later blocks.
                scores = contenders[chunk[i]]
                if scores and scores[0] > 0.881:
                    strong += 1
                    if strong == 2:
                        return None
        proposal = corroborated(contenders, matches)
        if proposal is None:
            return None
        return (*proposal, len(contenders[proposal[0]]))
