"""Plain-language narration of tracking and memory events."""

from collections.abc import Sequence
from dataclasses import dataclass
from time import localtime, strftime
from typing import TextIO

from .tracking import Box, Track, iou

# How an arrival in memory is said. "seen" and "moved" arrive too if the object was gone.
ARRIVALS = {
    "appeared": "appeared",
    "uncertain": "appeared, identity uncertain",
    "reappeared": "reappeared",
    "long_return": "may have returned after a long absence",
    "recovered": "is back where it was",
    "seen": "is back",
    "moved": "is back",
}
DEPARTURES = {"missing", "track_lost"}


@dataclass
class _Change:
    since: float
    stamp: str
    text: str
    present: bool


@dataclass
class _Place:
    """Where an object was last said to be, and the place it is in now."""

    label: str
    said: Box
    box: Box
    since: float
    stamp: str


class Narrator:
    """Write one line per lasting change.

    With memory, lines follow memory events and use persistent object IDs. Without it, they
    follow confirmed tracks entering and leaving the tracker, with track IDs. An arrival, a
    departure or a move is said once it has lasted `settle` seconds, stamped with the time it
    began. Shorter ones cancel out, so an object that flickers is not announced each time. Live
    sources are stamped with the local clock, files with the source second.
    """

    def __init__(self, out: TextIO, *, live: bool, settle: float = 2.0) -> None:
        self.out = out
        self.live = live
        self.settle = settle
        self.labels: dict[int, str] = {}
        self.present: set[int] = set()  # Objects last said to be there.
        self.changes: dict[int, _Change] = {}
        self.unsaid: set[int] = set()  # Objects that left before they were announced.
        self.places: dict[int, _Place] = {}
        self.tracked: set[int] = set()
        self.lines = 0

    def update(self, t: float, tracks: Sequence[Track], events: Sequence[dict] | None) -> None:
        """Narrate one frame. Pass memory events, or None when memory is off."""
        boxes = {s.id: s.measurement for s in tracks if s.observed and s.measurement}
        for s in tracks:
            self.labels[s.id] = s.label
        if events is None:
            current = {s.id for s in tracks if s.confirmed}
            for tid in sorted(current - self.tracked):
                self._arrive(t, tid, self.labels[tid], "appeared")
            for tid in sorted(self.tracked - current):
                self._leave(t, tid, self.labels.get(tid, "object"))
            for tid in sorted(current & boxes.keys()):
                self._place(t, tid, self.labels[tid], boxes[tid])
            self.tracked = current
        else:
            for e in events:
                kind, oid, tid = e.get("kind"), e.get("object_id"), e.get("track_id")
                if oid is None:
                    continue
                label = self.labels.get(tid, "object")
                if kind in DEPARTURES:
                    self._leave(t, oid, label)
                elif kind in ARRIVALS:
                    self._arrive(t, oid, label, kind)
                    if tid in boxes:
                        self._place(t, oid, label, boxes[tid])
        self._settle(t)
        for tid in self.labels.keys() - {s.id for s in tracks} - self.tracked:
            del self.labels[tid]

    def close(self) -> None:
        """Say the changes that were still waiting when the video ended."""
        self._settle(float("inf"))

    def _arrive(self, t: float, ident: int, label: str, kind: str) -> None:
        if ident in self.present:
            self.changes.pop(ident, None)  # It came back before its departure was said.
        elif ident not in self.changes:
            if ident in self.unsaid and kind not in ("appeared", "uncertain"):
                kind = "appeared"
            self._change(t, ident, f"{label} #{ident} {ARRIVALS[kind]}", True)

    def _leave(self, t: float, ident: int, label: str) -> None:
        if ident in self.present:
            if ident not in self.changes:
                self._change(t, ident, f"{label} #{ident} is no longer seen", False)
        elif self.changes.pop(ident, None):
            self.places.pop(ident, None)
            if len(self.unsaid) >= 4096:
                self.unsaid.clear()
            self.unsaid.add(ident)

    def _change(self, t: float, ident: int, text: str, present: bool) -> None:
        self.changes[ident] = _Change(t, self._stamp(t), text, present)

    def _place(self, t: float, ident: int, label: str, box: Box) -> None:
        place = self.places.get(ident)
        if place is None:
            self.places[ident] = _Place(label, box, box, t, self._stamp(t))
        elif iou(place.box, box) < 0.5:
            place.box, place.since, place.stamp = box, t, self._stamp(t)

    def _settle(self, t: float) -> None:
        due = []
        for ident, c in self.changes.items():
            if t - c.since >= self.settle:
                due.append((c.since, ident, c.stamp, c.text))
        for _, ident, *_ in due:
            if self.changes.pop(ident).present:
                self.present.add(ident)
                self.unsaid.discard(ident)
                if place := self.places.get(ident):
                    place.said = place.box
            else:
                self.present.discard(ident)
                self.places.pop(ident, None)
        for ident, place in self.places.items():
            if ident not in self.present or ident in self.changes:
                continue
            if t - place.since >= self.settle and iou(place.said, place.box) < 0.5:
                place.said = place.box
                due.append((place.since, ident, place.stamp, f"{place.label} #{ident} moved"))
        for _, _, stamp, text in sorted(due):
            self.out.write(f"{stamp}  {text}\n")
            self.lines += 1
        if due:
            self.out.flush()

    def _stamp(self, t: float) -> str:
        return strftime("%H:%M:%S", localtime()) if self.live else f"{t:7.1f} s"
