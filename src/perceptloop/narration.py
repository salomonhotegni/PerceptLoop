"""Plain-language narration of tracking and memory events."""

from collections.abc import Sequence
from time import localtime, strftime
from typing import TextIO

from .tracking import Track

# How each memory event kind is said. "seen" repeats every frame and is not narrated.
PHRASES = {
    "appeared": "appeared",
    "uncertain": "appeared, identity uncertain",
    "reappeared": "reappeared",
    "long_return": "may have returned after a long absence",
    "moved": "moved",
    "missing": "is missing from where it was",
    "recovered": "is back where it was",
    "track_lost": "is no longer tracked",
}


class Narrator:
    """Write one line per notable event.

    With memory, lines follow memory events and use persistent object IDs. Without it,
    they follow confirmed tracks entering and leaving the tracker, with track IDs. A line
    repeating the same event for the same ID within `cooldown` seconds is skipped. Live
    sources are stamped with the local clock, files with the source second.
    """

    def __init__(self, out: TextIO, *, live: bool, cooldown: float = 2.0) -> None:
        self.out = out
        self.live = live
        self.cooldown = cooldown
        self.labels: dict[int, str] = {}
        self.present: set[int] = set()
        self.said: dict[tuple[str, int], float] = {}
        self.lines = 0

    def update(self, t: float, tracks: Sequence[Track], events: Sequence[dict] | None) -> None:
        """Narrate one frame. Pass memory events, or None when memory is off."""
        for s in tracks:
            self.labels[s.id] = s.label
        if events is None:
            current = {s.id for s in tracks if s.confirmed}
            for tid in sorted(current - self.present):
                self._say(t, "appeared", tid, f"{self.labels[tid]} #{tid} appeared")
            for tid in sorted(self.present - current):
                label = self.labels.get(tid, "object")
                self._say(t, "lost", tid, f"{label} #{tid} is no longer tracked")
            self.present = current
        else:
            for e in events:
                kind, oid = e.get("kind"), e.get("object_id")
                if kind in PHRASES and oid is not None:
                    label = self.labels.get(e.get("track_id"), "object")
                    self._say(t, kind, oid, f"{label} #{oid} {PHRASES[kind]}")
        listed = {s.id for s in tracks}
        for tid in self.labels.keys() - listed - self.present:
            del self.labels[tid]
        if len(self.said) > 1024:
            self.said = {k: v for k, v in self.said.items() if t - v < self.cooldown}

    def _say(self, t: float, kind: str, ident: int, text: str) -> None:
        key = (kind, ident)
        if key in self.said and t - self.said[key] < self.cooldown:
            return
        self.said[key] = t
        stamp = strftime("%H:%M:%S", localtime()) if self.live else f"{t:7.1f} s"
        self.out.write(f"{stamp}  {text}\n")
        self.out.flush()
        self.lines += 1
