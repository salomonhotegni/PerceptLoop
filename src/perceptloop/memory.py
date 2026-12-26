"""Bounded working identities with conservative, non-biometric color matching."""

import json
from collections import Counter
from contextlib import nullcontext
from math import log
from pathlib import Path
from sqlite3 import Row
from time import perf_counter, time

import cv2
import numpy as np

from .adaptive import Anchors
from .calibration import Calibration
from .camera import Move, Place
from .core import EXCLUDED, Detection, Image, Settings
from .enrollment import Enrollment, corroborated
from .episodes import DECISIONS, RECOVERIES, Episodes
from .gallery import Gallery
from .retrieval import ViewCache
from .scheduling import Load
from .tracking import Box, Track, covered, iou
from .views import Views, view

MIN_CONFIDENCE = 0.55
MIN_SIMILARITY = 0.90
MARGIN = 0.08
PLACE_IOU = 0.5
PLACE_SIMILARITY = 0.6
# An object lost for up to NEAR_SECONDS may have moved by NEAR_DISTANCE times its size.
NEAR_SECONDS = 2.0
NEAR_DISTANCE = 1.0
NEAR_AREA = 3.0
NEAR_CLEAR = 2.0
# Overlap at which two tracks of one class count as one object.
DUPLICATE_IOU = 0.5
DUPLICATE_COVER = 0.8
# A new track is taken for a lost object if the evidence reaches ENOUGH. It is the log-odds of a
# match, fitted on the tuning videos: BASE, plus LEAD for each point by which the track looks
# more like the object than different objects look like each other, minus AWAY times the log of
# the distance in object sizes, minus CROWD times the log of the number of such objects seen
# lately. ALIKE is the similarity that any match needs.
BASE = 1.75
LEAD = 4.75
AWAY = 1.25
CROWD = 0.7
ENOUGH = 0.85
ALIKE = 0.5
# Difference in evidence below which two objects once seen together are a tie.
TIE = 0.3
# Difference in similarity below which two objects look the same.
TWIN = 0.02
# Missed detections after which a track may lose its object to a new track.
HELD_MISSES = 2


def region(image: Image, box: Box) -> Image | None:
    """The box resized to 32x32, unless it is too small."""
    x, y, r, b = box
    patch = image[max(y, 0) : max(b, 0), max(x, 0) : max(r, 0)]
    if not patch.size or min(patch.shape[:2]) < 6:
        return None
    return cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA)


def color(small: Image | None) -> np.ndarray | None:
    """Square-root color histogram of a region. Never retain the crop."""
    if small is None:
        return None
    hist = cv2.calcHist([small], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3)
    return np.sqrt(hist.ravel() / 1024).astype("<f4")


def descriptor(image: Image, box: Box) -> np.ndarray | None:
    return color(region(image, box))


def area(box: Box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def cover(a: Box, b: Box) -> float:
    """Share of the smaller box that lies inside the other."""
    joint = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return joint / max(1, min(area(a), area(b)))


def shift(a: Box, b: Box) -> float:
    """Distance between the centers divided by the mean size."""
    dx, dy = (a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2
    return float(np.hypot(dx, dy)) * 2 / max(1.0, area(a) ** 0.5 + area(b) ** 0.5)


def scale(a: Box, b: Box) -> float:
    """Area of the larger box divided by that of the smaller one."""
    return max(area(a), area(b)) / max(1, min(area(a), area(b)))


class ObjectMemory:
    def __init__(self, store: Episodes, cfg: Settings) -> None:
        self.store = store
        self.cfg = cfg
        self.links: dict[int, int] = {}
        # Track ID -> object ID of the linked track that it duplicates.
        self.doubles: dict[int, int] = {}
        # Track ID -> first and last measured source time, deferrals. No descriptors.
        self.waiting: dict[int, tuple[float, float, int]] = {}
        self.last_waits: list[dict[str, object]] = []
        self.events: Counter[str] = Counter()
        self.risk: str | None = None
        self.last_update_ms: float | None = None
        self.last_purge = 0.0
        self.last_events: list[dict] = []
        self.working: dict[int, tuple[Box, np.ndarray]] = {}
        # Other appearance options and calibrated scores keep the stored descriptors instead.
        plain = cfg.appearance == "color" and not cfg.gallery_size and not cfg.match_calibration
        self.views = Views() if plain else None
        # Object ID -> where its last box would be now, given how the camera moved since.
        self.places: dict[int, Place] = {}
        self.missing: set[int] = set()
        self.negative: set[int] = set()
        expected = 4 * (64 + 672 if cfg.appearance == "hybrid" else 64)
        if store.db.execute(
            "SELECT 1 FROM objects WHERE length(descriptor)<>? LIMIT 1", (expected,)
        ).fetchone():
            raise ValueError(
                "Incompatible appearance descriptors. Use a separate database per appearance mode."
            )
        self.calibration = (
            Calibration.load(Path(cfg.match_calibration)) if cfg.match_calibration else None
        )
        self.enrollment = Enrollment(store.db, cfg, store.session)
        has_recoveries = store.validate_recoveries()
        has_decisions = store.validate_decisions()
        self.anchors = Anchors(store.db, cfg, self.events)
        self.gallery = Gallery(store.db, cfg, expected)
        self.anchors.initialize()
        self.enrollment.initialize()
        if cfg.robust_memory and not has_recoveries:
            store.db.execute(RECOVERIES)
        if self.calibration and not has_decisions:
            store.db.execute(DECISIONS)
        if store.view_cache:
            store.view_cache.clear()
        store.view_cache = ViewCache(store.db, cfg, store.session) if cfg.fast_retrieval else None

    def lifecycle(self) -> dict[str, int]:
        """Aggregate storage counters for robust memory, sampled outside association."""
        db = self.store.db
        objects, events, views = db.execute(
            """SELECT (SELECT count(*) FROM objects), (SELECT count(*) FROM events),
            (SELECT count(*) FROM identity_views)"""
        ).fetchone()
        pages = db.execute("PRAGMA page_count").fetchone()[0]
        size = db.execute("PRAGMA page_size").fetchone()[0]
        return dict(
            objects=objects,
            events=events,
            views=views,
            database_bytes=pages * size,
            free_pages=db.execute("PRAGMA freelist_count").fetchone()[0],
        )

    def check(self, image: Image, projected: dict[int, Box] | None = None) -> str | None:
        """Check last measured regions without changing the observation history."""
        if self.risk:
            return self.risk
        return "memory_mismatch" if self.mismatch_box(image, projected) is not None else None

    def mismatch_box(self, image: Image, projected: dict[int, Box] | None = None) -> Box | None:
        for tid, (box, previous) in self.working.items():
            if projected:
                box = projected.get(tid, box)
            current = descriptor(image, box)
            if current is None or float(previous @ current) < 0.80:
                return box
        return None

    def _record(self, tid: int, oid: int, kind: str, score: float | None = None) -> None:
        self.events[kind] += 1
        self.last_events.append(dict(track_id=tid, object_id=oid, kind=kind, similarity=score))

    def update(
        self,
        t: float,
        image: Image,
        tracks: list[Track],
        detected: bool,
        *,
        roi: Box | None = None,
        detections: list[Detection] | None = None,
        load: Load | None = None,
    ) -> None:
        started = perf_counter()
        self.last_update_ms = None
        self.last_events = []
        self.last_waits = []
        active = {s.id for s in tracks}
        self.doubles = {tid: oid for tid, oid in self.doubles.items() if tid in active}
        for tid in self.waiting.keys() - active:
            del self.waiting[tid]
            self.events["identity_abandoned"] += 1
        lost = self.links.keys() - active
        now = time()
        if not detected and not lost and now - self.last_purge < 60:
            return
        db = self.store.db
        cache = self.store.view_cache
        with cache.synchronize(now) if cache else nullcontext(), db:
            if now - self.last_purge >= 60:
                self.store.purge(now)
                self.gallery.purge(now)
                self.anchors.purge(now)
                self.enrollment.purge(now)
                self.store.bound(self.cfg, set(self.links.values()))
                self.last_purge = now
            for tid in sorted(lost):
                self.missing.discard(tid)
                self.negative.discard(tid)
                self.working.pop(tid, None)
                oid = self.links.pop(tid)
                if db.execute("UPDATE objects SET status='track_lost' WHERE id=?", (oid,)).rowcount:
                    self.store.event(oid, tid, t, now, "track_lost")
                    self._record(tid, oid, "track_lost")
            if detected:
                self.anchors.begin(load or Load())
                self._associate(t, image, tracks, now, roi, detections or [])
            if self.last_events:
                self.store.bound(self.cfg, set(self.links.values()))

        self.last_update_ms = (perf_counter() - started) * 1000

    def _same_place(
        self, t: float, track: Track, vector: np.ndarray | None, rows: dict[int, Row]
    ) -> tuple[int, float | None] | None:
        """The recently lost object of this class whose last box the track covers, if any.

        Needs a camera that does not move. Unlike a match by color, it accepts low scores.
        """
        reserved = set(self.links.values())
        best = None
        near = []
        for oid, row in rows.items():
            if (
                row["label"] != track.label
                or oid in reserved
                or row["session"] != self.store.session
                or not 0 <= t - row["source_s"] <= self.cfg.reid_seconds
            ):
                continue
            box = json.loads(row["box"])
            overlap = iou(box, track.measurement)
            similarity = None
            if vector is not None and row["descriptor"] is not None:
                similarity = min(1.0, float(vector @ np.frombuffer(row["descriptor"], dtype="<f4")))
                if similarity < PLACE_SIMILARITY:
                    continue
            if overlap >= PLACE_IOU and (best is None or overlap > best[0]):
                best = overlap, oid, similarity
            recent = t - row["source_s"] <= NEAR_SECONDS
            if recent and scale(box, track.measurement) <= NEAR_AREA:
                near.append((shift(box, track.measurement), oid, similarity))
        if best is None and near:
            near.sort(key=lambda n: n[:2])
            clear = len(near) == 1 or near[1][0] >= NEAR_CLEAR * near[0][0]
            if near[0][0] <= NEAR_DISTANCE and clear:
                best = near[0]
        return best and best[1:]

    def carry(self, move: Move) -> None:
        """Keep the places of lost objects in step with a camera that moved."""
        self.places = {oid: move.box(place) for oid, place in self.places.items()}

    def _returning(
        self, t: float, track: Track, vector: np.ndarray, rows: dict[int, Row], held: dict[int, int]
    ) -> tuple[int | None, float | None]:
        """The lost object of this class that the track most likely shows, and its similarity.

        Weighs looks against the distance from where the object would be now. Returns no object and
        a similarity if two different objects are about equally likely.
        """
        reserved = set(self.links.values()) - held.keys()
        recent = {
            oid: row
            for oid, row in rows.items()
            if row["label"] == track.label
            and row["session"] == self.store.session
            and 0 <= t - row["source_s"] <= self.cfg.reid_seconds
        }
        # How much the track looks like other objects: those in view are not the lost one.
        others = [
            self.views.score(oid, vector)
            for oid in self.links.values()
            if oid in recent and oid in self.views and oid not in held
        ]
        in_view = max(others, default=0.0)
        likely = []
        for oid, row in recent.items():
            if oid in reserved or oid not in self.views:
                continue
            similarity = self.views.score(oid, vector)
            if similarity < ALIKE:
                continue
            lead = similarity - max(in_view, self.views.rival(oid), ALIKE)
            away = shift(self.places.get(oid) or json.loads(row["box"]), track.measurement)
            evidence = BASE + LEAD * lead - AWAY * log(0.1 + away) - CROWD * log(len(recent))
            likely.append((evidence, similarity, oid))
        if not likely:
            return None, None
        best, similarity, oid = max(likely)
        # Two IDs that were never seen at the same time may well be one object.
        twins = [(e, s) for e, s, other in likely if self.views.together(oid, other)]
        if best >= ENOUGH:
            tie = any(best - e < TIE for e, _ in twins)
            return None if tie else oid, similarity
        # Too weak, but the look alone would do if there were no second object like it.
        unclear = similarity >= MIN_SIMILARITY and any(similarity - s < TWIN for _, s in twins)
        return None, similarity if unclear else None

    def _double(self, track: Track, tracks: list[Track]) -> int | None:
        """The track of this class, linked or stronger, that covers the same object."""
        for other in tracks:
            if other.id == track.id or other.label != track.label or not other.confirmed:
                continue
            if other.id not in self.links and (
                not other.observed
                or (other.last_confidence, -other.id) <= (track.last_confidence, -track.id)
            ):
                continue
            box = other.measurement or other.box
            if (
                iou(track.measurement, box) >= DUPLICATE_IOU
                or cover(track.measurement, box) >= DUPLICATE_COVER
            ):
                return other.id
        return None

    def _defer(
        self, track: Track, t: float, score: float | None, evidence: dict[str, object]
    ) -> bool:
        first, last, count = self.waiting.get(track.id, (t, t, 0))
        if count and t <= last:
            return True
        if (
            count >= 3
            or t - first >= 1
            or (not count and len(self.waiting) >= self.cfg.memory_capacity)
        ):
            return False
        reason = (
            "weak_query"
            if track.last_confidence < 0.75
            else ("calibration" if evidence else "unresolved")
        )
        self.waiting[track.id] = (first, t, count + 1)
        self.events["identity_deferred"] += 1
        self.last_waits.append(
            dict(
                track_id=track.id,
                label=track.label,
                source_s=t,
                confidence=track.last_confidence,
                similarity=score,
                reason=reason,
                attempt=count + 1,
                **evidence,
            )
        )
        return True

    def _associate(
        self,
        t: float,
        image: Image,
        tracks: list[Track],
        now: float,
        roi: Box | None,
        detections: list[Detection],
    ) -> None:
        self.risk = None
        rows = {
            r["id"]: r
            for r in self.store.db.execute("SELECT * FROM objects WHERE expires>?", (now,))
        }
        self.links = {tid: oid for tid, oid in self.links.items() if oid in rows}
        if self.views:
            self.views.keep(set(rows))
        self.places = {
            oid: place
            for oid, place in self.places.items()
            if oid in rows and t - rows[oid]["source_s"] <= self.cfg.reid_seconds
        }
        self.missing.intersection_update(self.links)
        self.negative.intersection_update(self.links)
        features = {(d.label, d.box): d.embedding for d in detections if d.embedding}
        self.working = {
            tid: v
            for tid, v in self.working.items()
            if tid in self.links and not covered(v[0], roi)
        }
        reserved = set(self.links.values())
        # Object ID -> track that no longer sees it, so that a new track may take over.
        held = {
            self.links[s.id]: s.id
            for s in tracks
            if s.id in self.links and not s.observed and s.misses >= HELD_MISSES
        }
        eligible = []
        distant = set()
        historical: dict[str, list[int]] = {}
        samples = {}
        arrivals = {
            s.label
            for s in tracks
            if s.confirmed
            and s.observed
            and s.id not in self.links
            and s.label.strip().casefold() not in EXCLUDED
        }
        for row in rows.values():
            if row["label"] not in arrivals:
                continue
            age = (
                t - row["source_s"]
                if row["session"] == self.store.session
                else now - row["last_utc"]
            )
            if self.views and row["id"] in self.views and age <= self.cfg.reid_seconds:
                continue  # Compared by its views instead.
            if row["id"] not in reserved and 0 <= age <= max(
                self.cfg.reid_seconds, 3600 * self.cfg.long_reid_hours
            ):
                if self.cfg.robust_memory and age > self.cfg.reid_seconds and row["hits"] >= 3:
                    historical.setdefault(row["label"], []).append(row["id"])
                    distant.add(row["id"])
                if self.cfg.gallery_size:
                    views = self.gallery.samples(row["id"], now)
                    if views:
                        samples[row["id"]] = views
                if row["id"] not in samples and (
                    row["descriptor"] is None or row["confidence"] < MIN_CONFIDENCE
                ):
                    continue
                eligible.append(row)
                if age > self.cfg.reid_seconds:
                    distant.add(row["id"])
        # Build proposals first so two simultaneous arrivals cannot claim the same object.
        pending = []
        proposals: Counter[int] = Counter()
        for s in tracks:
            if s.label.strip().casefold() in EXCLUDED:
                continue
            if not s.observed and not covered(s.box, roi):
                continue
            if s.observed:
                self.negative.discard(s.id)
            # Keep raw detector output intact. Conflicting near-identical boxes
            # should not seed separate persistent records for a single region.
            if s.measurement is not None and any(
                other.measurement is not None
                and other.label != s.label
                and (
                    other.last_confidence >= s.last_confidence
                    or other.label.strip().casefold() in EXCLUDED
                )
                and iou(s.measurement, other.measurement) >= 0.9
                for other in tracks
            ):
                self.events["conflict_skips"] += 1
                continue
            if not s.observed or not s.confirmed:
                # Require repeated negative evidence, never a skipped inference.
                if (
                    not s.observed
                    and roi is None
                    and s.misses >= 2
                    and s.id in self.negative
                    and s.id in self.links
                    and s.id not in self.missing
                ):
                    oid = self.links[s.id]
                    self.store.event(oid, s.id, t, now, "missing")
                    self._record(s.id, oid, "missing")
                    self.missing.add(s.id)
                    self.store.db.execute("UPDATE objects SET status='missing' WHERE id=?", (oid,))
                if not s.observed and roi is None and s.id in self.links:
                    self.negative.add(s.id)
                self.risk = "unconfirmed" if not s.confirmed else "missing"
                continue
            if s.measurement is None:
                continue
            if s.id not in self.links and (other := self._double(s, tracks)) is not None:
                self.events["duplicate_skips"] += 1
                if other in self.links:
                    self.doubles[s.id] = self.links[other]
                continue
            inherited = self.doubles.pop(s.id, None)
            small = region(image, s.measurement)
            histogram = color(small)
            vector = histogram
            if self.cfg.appearance == "hybrid" and histogram is not None:
                embedding = features.get((s.label, s.measurement))
                if not isinstance(embedding, bytes) or len(embedding) != 672 * 4:
                    vector = None
                else:
                    vector = np.concatenate(
                        (histogram * 0.35**0.5, np.frombuffer(embedding, dtype="<f4") * 0.65**0.5)
                    ).astype("<f4")
            oid = self.links.get(s.id)
            look = view(small) if self.views and small is not None else None
            score = None
            history = None
            kind = "appeared"
            if oid is not None:
                old = rows[oid]
                kind = "moved" if iou(json.loads(old["box"]), s.measurement) < 0.5 else "seen"
                if vector is not None and old["descriptor"] is not None:
                    similarity = float(vector @ np.frombuffer(old["descriptor"], dtype="<f4"))
                    if similarity < 0.45:
                        self.risk = "appearance_change"
                        self.store.db.execute(
                            "UPDATE objects SET status='track_lost' WHERE id=?", (oid,)
                        )
                        self.store.event(oid, s.id, t, now, "track_lost")
                        self._record(s.id, oid, "track_lost")
                        del self.links[s.id]
                        oid = None
                        kind = "uncertain"
            elif inherited in rows and inherited not in reserved:
                oid = inherited
                proposals[oid] += 1
                kind = "reappeared"
                self.events["double_inherits"] += 1
            elif self.cfg.fixed_camera and (found := self._same_place(t, s, vector, rows)):
                oid, score = found
                proposals[oid] += 1
                kind = "reappeared"
                self.events["same_place"] += 1
            elif (
                look is not None
                and (found := self._returning(t, s, look, rows, held))[1] is not None
            ):
                oid, score = found
                kind = "uncertain"
                if oid is not None:
                    proposals[oid] += 1
                    kind = "reappeared"
            elif vector is not None and s.last_confidence >= MIN_CONFIDENCE:
                matches = sorted(
                    (
                        (
                            self.gallery.score(vector, samples[row["id"]], s.last_confidence)
                            if row["id"] in samples
                            else min(
                                1.0, float(vector @ np.frombuffer(row["descriptor"], dtype="<f4"))
                            ),
                            row["id"],
                        )
                        for row in eligible
                        if row["label"] == s.label
                    ),
                    reverse=True,
                )
                if matches:
                    score, candidate = matches[0]
                    long_gap = candidate in distant
                    supported = not long_gap or (
                        rows[candidate]["hits"] >= 3
                        and min(rows[candidate]["confidence"], s.last_confidence) >= 0.75
                    )
                    threshold = 0.96 if long_gap else MIN_SIMILARITY
                    if long_gap and candidate in samples:
                        supported = rows[candidate]["hits"] >= 3 and s.last_confidence >= 0.65
                        threshold = self.cfg.gallery_threshold
                    if supported and score >= threshold:
                        if len(matches) > 1 and score - matches[1][0] < (
                            0.12 if long_gap else MARGIN
                        ):
                            kind = "uncertain"
                        else:
                            oid = candidate
                            proposals[oid] += 1
                            kind = "reappeared"
                    if (
                        self.anchors.enabled
                        and oid is None
                        and supported
                        and s.last_confidence >= 0.75
                        and score >= threshold - 0.10
                    ):
                        kind = "uncertain"
                        close = [
                            key
                            for similarity, key in matches
                            if score - similarity < (0.12 if long_gap else MARGIN)
                        ]
                        if all(
                            key not in distant
                            or (rows[key]["hits"] >= 3 and rows[key]["confidence"] >= 0.75)
                            for key in close
                        ):
                            oid = self.anchors.verify(
                                close, now, features.get((s.label, s.measurement))
                            )
                            if oid is not None:
                                score = next(value for value, key in matches if key == oid)
                                kind = "reappeared"
                                proposals[oid] += 1
                if oid is None and s.last_confidence >= 0.75 and s.label in historical:
                    keys = historical[s.label]
                    cache = self.store.view_cache
                    if cache and cache.cfg == self.cfg and len(keys) <= self.cfg.memory_capacity:
                        result = cache.search(keys, vector, t, now, matches)
                    else:
                        views = {key: self.enrollment.scores(key, vector, t, now) for key in keys}
                        proposal = corroborated(views, matches)
                        result = (*proposal, len(views[proposal[0]])) if proposal else None
                    if result:
                        oid, score, second, count = result
                        history = dict(corroborating_similarity=second, view_count=count)
                        proposals[oid] += 1
                        kind = "reappeared"
            else:
                kind = "uncertain"
            pending.append((s, vector, oid, kind, score, histogram, history, look))

        for s, vector, oid, kind, score, histogram, history, look in pending:
            was_missing = s.id in self.missing
            self.missing.discard(s.id)
            if kind == "reappeared" and proposals[oid] > 1:
                oid = None
                kind = "uncertain"
            evidence = {}
            if kind == "reappeared" and self.calibration and score is not None:
                confidence = self.calibration.estimate(score)
                cutoff = self.cfg.min_match_confidence
                decision = "accepted"
                if confidence is None or confidence < cutoff:
                    decision = "unsupported" if confidence is None else "low_confidence"
                    oid = None
                    kind = "uncertain"
                evidence = dict(
                    match_confidence=confidence, match_cutoff=cutoff, match_decision=decision
                )
            if (
                self.cfg.defer_identity
                and oid is None
                and s.label in arrivals
                and s.label in historical
                and s.id not in self.links
                and vector is not None
                and (
                    s.id in self.waiting
                    or s.last_confidence < 0.75
                    or (score is not None and score >= 0.80)
                )
                and self._defer(s, t, score, evidence)
            ):
                continue
            if oid is None or kind == "reappeared":
                if len(self.links) >= self.cfg.memory_capacity:
                    self.events["capacity_skips"] += 1
                    continue
            if kind == "reappeared" and oid in distant:
                kind = "long_return"
            elif was_missing and kind == "seen":
                kind = "recovered"
            if (kind == "uncertain" or s.last_confidence < MIN_CONFIDENCE) and not self.risk:
                self.risk = "uncertain_identity"
            feature = (
                vector.tobytes()
                if vector is not None
                and s.last_confidence >= MIN_CONFIDENCE
                and kind != "uncertain"
                else None
            )
            oid = self.store.observe(oid, s, t, now, feature, kind, score, self.cfg)
            if history and kind == "long_return":
                self.events["history_recovered"] += 1
                self.store.db.execute(
                    "INSERT INTO identity_recoveries VALUES(last_insert_rowid(),:corroborating_similarity,:view_count)",
                    history,
                )
            if evidence:
                self.events["match_" + evidence["match_decision"]] += 1
                self.store.db.execute(
                    "INSERT INTO match_decisions VALUES(last_insert_rowid(),:match_confidence,:match_cutoff,:match_decision)",
                    evidence,
                )
            if oid in held and held[oid] != s.id:
                previous = held.pop(oid)
                del self.links[previous]
                self.missing.discard(previous)
                self.negative.discard(previous)
                self.working.pop(previous, None)
                self.events["handovers"] += 1
            if look is not None:
                self.views.learn(oid, look, s.last_confidence >= MIN_CONFIDENCE)
            waited = self.waiting.pop(s.id, None)
            if waited:
                self.events[
                    "identity_reused" if kind in ("long_return", "reappeared") else "identity_new"
                ] += 1
            self.links[s.id] = oid
            self.places[oid] = s.measurement
            if feature is not None:
                self.working[s.id] = (s.measurement, histogram)
                if vector is not None and kind not in ("long_return", "reappeared"):
                    self.gallery.learn(oid, vector, s.last_confidence, now)
                    if self.store.view_cache:
                        self.store.view_cache.discard(oid)
                    self.enrollment.learn(oid, vector, s.last_confidence, t, now)
                    if self.anchors.enabled:
                        self.anchors.seed(
                            oid, s.last_confidence, now, features.get((s.label, s.measurement))
                        )
            self._record(s.id, oid, kind, score)
            self.last_events[-1].update(evidence)
            if waited:
                self.last_events[-1].update(
                    deferred_measurements=waited[2], identity_delay_ms=(t - waited[0]) * 1000
                )
            if history and kind == "long_return":
                self.last_events[-1].update(history)
        if self.views:
            seen: dict[str, set[int]] = {}
            for s in tracks:
                if s.observed and s.id in self.links:
                    seen.setdefault(s.label, set()).add(self.links[s.id])
            for oids in seen.values():
                self.views.meet(oids)
