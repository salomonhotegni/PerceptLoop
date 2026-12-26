"""One SQLite file per scene. No image blobs or source paths."""

import json
import sqlite3
from contextlib import suppress
from pathlib import Path
from time import time
from uuid import uuid4

from .core import Settings
from .retrieval import ViewCache
from .tracking import Track

RECOVERIES = """CREATE TABLE identity_recoveries(
 event_seq INTEGER PRIMARY KEY REFERENCES events(seq) ON DELETE CASCADE,
 corroborating_similarity REAL NOT NULL, view_count INTEGER NOT NULL)"""

DECISIONS = """CREATE TABLE match_decisions(
 event_seq INTEGER PRIMARY KEY REFERENCES events(seq) ON DELETE CASCADE,
 match_confidence REAL, match_cutoff REAL NOT NULL, match_decision TEXT NOT NULL)"""

APP_ID = 0x504C4F50
SCHEMA = f"""
BEGIN;
CREATE TABLE objects(
 id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT NOT NULL, first_utc REAL NOT NULL,
 last_utc REAL NOT NULL, expires REAL NOT NULL, session TEXT NOT NULL,
 source_s REAL NOT NULL, box TEXT NOT NULL, confidence REAL NOT NULL,
 descriptor BLOB, hits INTEGER NOT NULL, status TEXT NOT NULL);
CREATE TABLE events(
 seq INTEGER PRIMARY KEY AUTOINCREMENT, object_id INTEGER NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
 session TEXT NOT NULL, source_s REAL NOT NULL, at_utc REAL NOT NULL,
 track_id INTEGER NOT NULL, kind TEXT NOT NULL, box TEXT, confidence REAL, similarity REAL);
CREATE INDEX object_events ON events(object_id,seq);
PRAGMA application_id={APP_ID};
PRAGMA user_version=1;
COMMIT;
"""


class Episodes:
    def __init__(self, path: Path | None, *, create: bool = False, readonly: bool = False) -> None:
        if path is not None and path.suffix.lower() not in (".sqlite", ".sqlite3", ".db"):
            raise ValueError("Use a dedicated .sqlite, .sqlite3 or .db file for one scene")
        uri = ":memory:"
        if path:
            mode = "ro" if readonly else "rwc" if create else "rw"
            uri = path.resolve().as_uri() + "?mode=" + mode
        self.db = sqlite3.connect(uri, uri=True, timeout=1)
        self.db.row_factory = sqlite3.Row
        self.session = uuid4().hex
        self.view_cache: ViewCache | None = None
        self.streaming = False
        try:
            self.db.execute("PRAGMA foreign_keys=ON")
            app = self.db.execute("PRAGMA application_id").fetchone()[0]
            version = self.db.execute("PRAGMA user_version").fetchone()[0]
            if (
                create
                and not app
                and not version
                and not self.db.execute("SELECT 1 FROM sqlite_master").fetchone()
            ):
                self.db.executescript(SCHEMA)
            elif (app, version) != (APP_ID, 1):
                raise ValueError("Not a supported PerceptLoop memory file")
            if not readonly:
                self.db.execute("PRAGMA secure_delete=ON")
        except Exception:
            self.db.close()
            raise

    def stream(self) -> None:
        """Commit without waiting for the disk, for a run that writes many times per second.

        A power cut can lose the last seconds, but a crash of the program loses nothing.
        """
        with suppress(sqlite3.OperationalError):  # Busy: keep the slower mode.
            mode = self.db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            self.streaming = mode == "wal"
        if self.streaming:
            self.db.execute("PRAGMA synchronous=NORMAL")

    def close(self) -> None:
        if self.view_cache:
            self.view_cache.clear()
            self.view_cache = None
        if self.streaming:
            with suppress(sqlite3.OperationalError):  # Someone reads: the next run does it.
                self.db.execute("PRAGMA journal_mode=DELETE")  # Back to a single plain file.
        self.db.close()

    def validate_recoveries(self) -> bool:
        row = self.db.execute(
            "SELECT sql FROM sqlite_master WHERE name='identity_recoveries'"
        ).fetchone()
        if row and row[0] != RECOVERIES:
            raise ValueError("Incompatible identity recovery schema")
        return bool(row)

    def validate_decisions(self) -> bool:
        row = self.db.execute(
            "SELECT sql FROM sqlite_master WHERE name='match_decisions'"
        ).fetchone()
        if row and row[0] != DECISIONS:
            raise ValueError("Incompatible match decisions schema")
        return bool(row)

    def recent(
        self,
        limit: int,
        *,
        label: str | None = None,
        object_id: int | None = None,
        history: bool = False,
    ) -> list[dict]:
        if not 1 <= limit <= 1000:
            raise ValueError("Recall limit must be 1–1000")
        query = """SELECT id,label,first_utc,last_utc,session,source_s,box,confidence,hits,status
                 FROM objects o WHERE expires>? AND (? IS NULL OR label=?)
                 AND (? IS NULL OR id=?) ORDER BY last_utc DESC,id DESC LIMIT ?"""
        if history:
            columns = join = ""
            if self.validate_decisions():
                columns = ",d.match_confidence,d.match_cutoff,d.match_decision"
                join = "LEFT JOIN match_decisions d ON d.event_seq=e.seq"
            if self.validate_recoveries():
                columns += ",v.corroborating_similarity,v.view_count"
                join += " LEFT JOIN identity_recoveries v ON v.event_seq=e.seq"
            query = f"""SELECT e.*,o.label{columns} FROM events e JOIN objects o ON o.id=e.object_id {join}
                     WHERE o.expires>? AND (? IS NULL OR o.label=?)
                     AND (? IS NULL OR o.id=?) ORDER BY e.seq DESC LIMIT ?"""
        rows = self.db.execute(query, (time(), label, label, object_id, object_id, limit))
        return [dict(row) | {"box": json.loads(row["box"]) if row["box"] else None} for row in rows]

    def forget(self, object_id: int) -> bool:
        if self.view_cache:
            self.view_cache.discard(object_id)
        with self.db:
            return self.db.execute("DELETE FROM objects WHERE id=?", (object_id,)).rowcount == 1

    def purge(self, now: float) -> None:
        removed = self.db.execute("DELETE FROM objects WHERE expires<=?", (now,)).rowcount
        if removed and self.view_cache:
            self.view_cache.clear()

    def event(
        self,
        oid: int,
        tid: int,
        t: float,
        now: float,
        kind: str,
        track: Track | None = None,
        similarity: float | None = None,
    ) -> None:
        self.db.execute(
            "INSERT INTO events VALUES(NULL,?,?,?,?,?,?,?,?,?)",
            (
                oid,
                self.session,
                t,
                now,
                tid,
                kind,
                json.dumps(track.measurement) if track else None,
                track.last_confidence if track else None,
                similarity,
            ),
        )

    def observe(
        self,
        oid: int | None,
        s: Track,
        t: float,
        now: float,
        descriptor: bytes | None,
        kind: str,
        similarity: float | None,
        cfg: Settings,
    ) -> int:
        box = json.dumps(s.measurement)
        values = (
            now,
            now + 3600 * cfg.retention_hours,
            self.session,
            t,
            box,
            s.last_confidence,
            descriptor,
        )
        if oid is None:
            row = self.db.execute(
                "INSERT INTO objects VALUES(NULL,?,?,?,?,?,?,?,?,?,1,'observed')",
                (s.label, now, *values),
            )
            oid = int(row.lastrowid)
        else:
            self.db.execute(
                """UPDATE objects SET last_utc=?,expires=?,session=?,source_s=?,
                box=?,confidence=?,descriptor=?,hits=hits+1,status='observed' WHERE id=?""",
                (*values, oid),
            )
        self.event(oid, s.id, t, now, kind, s, similarity)
        return oid

    def bound(self, cfg: Settings, active: set[int]) -> None:
        rows = self.db.execute("SELECT id FROM objects ORDER BY last_utc DESC,id DESC").fetchall()
        keep = active.copy()
        for row in rows:
            if len(keep) < cfg.memory_capacity:
                keep.add(row[0])
            elif row[0] not in keep:
                self.db.execute("DELETE FROM objects WHERE id=?", (row[0],))
                if self.view_cache:
                    self.view_cache.discard(row[0])
        self.db.execute(
            """DELETE FROM events WHERE seq<=(
          SELECT seq FROM events ORDER BY seq DESC LIMIT 1 OFFSET ?)""",
            (cfg.history_capacity,),
        )
