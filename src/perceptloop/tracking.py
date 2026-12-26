"""Online class-gated association with independent constant-velocity center filters."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt

import cv2
import numpy as np

from .camera import Move
from .core import EXCLUDED, Detection, Image
from .flow import Motion, estimate, thumbnail

Box = tuple[int, int, int, int]
Look = Callable[[Box], np.ndarray | None]

GATE = 0.25  # Overlap that any match needs.
# A detection that looks less similar to a track than this belongs to another object. The
# limit is LOOK_NEAR if the detection also overlaps another track of the class by NEAR.
LOOK = 0.6
LOOK_NEAR = 0.8
NEAR = 0.1
# At this overlap the box has not moved, so another look means other light, not another object.
STILL = 0.9
KEEP = 0.8  # Weight of the earlier views in the look of a track.


def covered(box: Box, roi: Box | None) -> bool:
    if roi is None:
        return True
    return roi[0] <= box[0] and roi[1] <= box[1] and box[2] <= roi[2] and box[3] <= roi[3]


def iou(a: Box, b: Box) -> float:
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


@dataclass(frozen=True)
class Track:
    id: int
    label: str
    box: Box
    last_confidence: float
    observed: bool
    confirmed: bool
    misses: int
    age_since_seen: float
    sigma_px: float
    measurement: Box | None = None


class _State:
    def __init__(self, uid: int, d: Detection, t: float) -> None:
        self.id = uid
        self.last = Detection(d.box, d.label, d.confidence)
        self.seen = t
        self.hits = 1
        self.misses = 0
        self.observed = True
        self.look: np.ndarray | None = None
        self.zoom = 1.0  # Growth by camera motion since the last measurement.
        self.filter = cv2.KalmanFilter(4, 2, 0, cv2.CV_64F)
        f = self.filter
        f.measurementMatrix = np.eye(2, 4)
        f.measurementNoiseCov = np.eye(2) * 9
        self._reset_motion(d)

    def _reset_motion(self, d: Detection) -> None:
        f = self.filter
        f.errorCovPost = np.diag([9.0, 9.0, 40000.0, 40000.0])
        f.statePost = np.vstack((self.center(d), np.zeros((2, 1))))

    @staticmethod
    def center(d: Detection) -> np.ndarray:
        x, y, r, b = d.box
        return np.array([[(x + r) / 2], [(y + b) / 2]])

    def predict(self, dt: float, motion: Motion | None = None) -> None:
        f = self.filter
        if motion and dt > 0:
            camera = np.asarray(motion.camera or (0.0, 0.0))
            shift = motion.local.get(self.id)
            state = f.statePost.copy()
            state[:2, 0] += camera
            if shift is not None:
                # Velocity is relative to camera translation. Blend the residual
                # displacement into the prediction without recording a detector hit.
                velocity = (np.asarray(shift) - camera) / dt
                state[2:, 0] = 0.2 * state[2:, 0] + 0.8 * velocity
            f.statePost = state
        transition = np.eye(4)
        transition[0, 2] = transition[1, 3] = dt
        f.transitionMatrix = transition
        # White acceleration noise, 100 px/s^2 per axis.
        g = np.vstack((np.eye(2) * dt**2 / 2, np.eye(2) * dt))
        f.processNoiseCov = 10000 * (g @ g.T)
        f.predict()
        self.observed = False

    def move(self, move: Move) -> None:
        """Follow the camera. The velocity stays relative to the scene."""
        f = self.filter
        turn = np.array([[move.a, -move.b], [move.b, move.a]])
        state = f.statePost.copy()
        state[:2, 0] = move.point(*state[:2, 0])
        state[2:, 0] = turn @ state[2:, 0]
        both = np.kron(np.eye(2), turn)
        f.statePost, f.errorCovPost = state, both @ f.errorCovPost @ both.T
        self.zoom *= move.zoom

    def correct(self, d: Detection, t: float, *, reset_motion: bool = False) -> None:
        if reset_motion:
            self._reset_motion(d)
        else:
            self.filter.correct(self.center(d))
        self.last, self.seen = Detection(d.box, d.label, d.confidence), t
        self.misses = 0
        self.zoom = 1.0
        self.hits += 1
        self.observed = True

    def box(self) -> Box:
        x, y = self.filter.statePost[:2, 0]
        left, top, r, b = self.last.box
        w, h = round((r - left) * self.zoom), round((b - top) * self.zoom)
        left, up = round(x - w / 2), round(y - h / 2)
        return left, up, left + w, up + h

    def snapshot(self, t: float) -> Track:
        return Track(
            self.id,
            self.last.label,
            self.box(),
            self.last.confidence,
            self.observed,
            self.hits >= 2,
            self.misses,
            t - self.seen,
            sqrt(max(0, self.filter.errorCovPost[0, 0])),
            self.last.box if self.observed else None,
        )


class Tracker:
    def __init__(
        self,
        max_age: float = 1.0,
        *,
        flow: bool = False,
        confirmed_miss_limit: int = 3,
        recover_overlap: bool = False,
        hide_stale: bool = False,
        recover_last_observation: bool = False,
        reset_recovered_motion: bool = False,
        start_confidence: float = 0.0,
        weak_iou: float = 0.5,
    ) -> None:
        if confirmed_miss_limit < 1:
            raise ValueError("Confirmed miss limit must be positive")
        self.states: list[_State] = []
        self.uid = 0
        self.time: float | None = None
        self.max_age = max_age
        self.flow = flow
        self.confirmed_miss_limit = confirmed_miss_limit
        self.recover_overlap = recover_overlap
        self.hide_stale = hide_stale
        self.recover_last_observation = recover_last_observation
        self.reset_recovered_motion = reset_recovered_motion
        # Weaker detections only continue confirmed tracks, after the others are matched.
        self.start_confidence = start_confidence
        self.weak_iou = weak_iou
        self.gray: Image | None = None
        self.shape: tuple[int, int] | None = None
        self.motion: Motion | None = None

    def prepare(self, image: Image, t: float) -> bool:
        """Prepare a single transition before scheduling and taking a worker snapshot."""
        shape = image.shape[:2]
        gray = thumbnail(image)
        self.motion = None
        if (
            self.gray is not None
            and self.shape == shape
            and self.time is not None
            and 0 < t - self.time <= 0.25
        ):
            self.motion = estimate(self.gray, gray, shape, {s.id: s.box() for s in self.states})
        self.gray, self.shape = gray, shape
        return any(
            s.hits >= 2 and (self.motion is None or s.id not in self.motion.local)
            for s in self.states
        )

    def fork(self) -> "Tracker":
        """Snapshot state needed by the next prediction without aliasing OpenCV filters."""
        branch = Tracker(
            self.max_age,
            flow=self.flow,
            confirmed_miss_limit=self.confirmed_miss_limit,
            recover_overlap=self.recover_overlap,
            hide_stale=self.hide_stale,
            recover_last_observation=self.recover_last_observation,
            reset_recovered_motion=self.reset_recovered_motion,
            start_confidence=self.start_confidence,
            weak_iou=self.weak_iou,
        )
        branch.gray, branch.shape, branch.motion = self.gray, self.shape, self.motion
        branch.uid, branch.time = self.uid, self.time
        for state in self.states:
            clone = _State(state.id, state.last, state.seen)
            clone.hits, clone.misses, clone.observed = state.hits, state.misses, state.observed
            clone.zoom, clone.look = state.zoom, state.look
            clone.filter.statePost = state.filter.statePost.copy()
            clone.filter.errorCovPost = state.filter.errorCovPost.copy()
            branch.states.append(clone)
        return branch

    def projected_boxes(self, t: float) -> dict[int, Box]:
        """Project the current state without advancing the Kalman filter."""
        dt = 0 if self.time is None else t - self.time
        boxes = {}
        for state in self.states:
            x, y, r, b = state.box()
            vx, vy = state.filter.statePost[2:, 0]
            dx, dy = round(dt * vx), round(dt * vy)
            if self.motion:
                cx, cy = self.motion.camera or (0.0, 0.0)
                dx, dy = round(cx + dt * vx), round(cy + dt * vy)
                if state.id in self.motion.local:
                    u, v = self.motion.local[state.id]
                    dx, dy = round(0.8 * u + 0.2 * dx), round(0.8 * v + 0.2 * dy)
            boxes[state.id] = (x + dx, y + dy, r + dx, b + dy)
        return boxes

    def recovery_target(self, t: float, threshold: float) -> tuple[str, Box] | None:
        """Prioritize recently missed, tentative, then uncertain non-person tracks."""
        projected = self.projected_boxes(t)
        candidates = []
        for state in self.states:
            if t - state.seen > self.max_age or state.last.label.strip().casefold() in EXCLUDED:
                continue
            box = projected[state.id]
            x, y, r, b = box
            ratio = self._uncertainty(state, t) / max(1, min(r - x, b - y))
            if state.misses:
                priority, reason = 3, "missed_track"
            elif state.hits < 2:
                priority, reason = 2, "tentative_track"
            elif ratio >= threshold:
                priority, reason = 1, "uncertain_track"
            else:
                continue
            candidates.append((priority, ratio, -state.id, reason, box))
        if not candidates:
            return None
        *_, reason, box = max(candidates)
        return reason, box

    def _uncertainty(self, state: _State, t: float) -> float:
        dt = 0 if self.time is None else t - self.time
        p = state.filter.errorCovPost
        variance = p[0, 0] + 2 * dt * p[0, 2] + dt**2 * p[2, 2] + 2500 * dt**4
        return sqrt(max(0, variance))

    def uncertainty_at(self, t: float) -> float:
        """One-step predictive sigma normalized to object scale, without changing filters."""
        risk = 0.0
        for state in self.states:
            x, y, r, b = state.last.box
            sigma = self._uncertainty(state, t) / max(1, min(r - x, b - y))
            risk = max(risk, sigma, float(state.misses))
        return risk

    def _recover(self, t: float, detections: list[Detection], used: set[int]) -> None:
        """Reconnect a confirmed missed track only when the remaining pair is unique."""
        pairs = []
        for i, state in enumerate(self.states):
            if state.observed or state.hits < 2:
                continue
            if self.recover_last_observation:
                if state.misses > 2 or t - state.seen > 0.125:
                    continue
            elif not state.misses:
                continue
            projected = state.box()
            for j, detection in enumerate(detections):
                if j in used or detection.label != state.last.label:
                    continue
                observed_overlap = iou(state.last.box, detection.box)
                if self.recover_last_observation:
                    eligible = observed_overlap >= 0.25
                else:
                    eligible = observed_overlap >= 0.35 and iou(projected, detection.box) >= 0.10
                if eligible:
                    pairs.append((i, j))
        tracks = Counter(i for i, _ in pairs)
        boxes = Counter(j for _, j in pairs)
        for i, j in pairs:
            if tracks[i] == boxes[j] == 1:
                if self.recover_last_observation and self.reset_recovered_motion:
                    self.states[i].correct(detections[j], t, reset_motion=True)
                else:
                    self.states[i].correct(detections[j], t)
                used.add(j)

    def _differs(self, i: int, d: Detection, overlap: float, look: Look | None) -> bool:
        """Whether a detection that overlaps track i shows a different object."""
        kept = self.states[i].look
        if look is None or kept is None or overlap >= STILL or (seen := look(d.box)) is None:
            return False
        similarity = float(kept @ seen)
        return similarity < LOOK or (
            similarity < LOOK_NEAR
            and any(
                k != i and s.hits >= 2 and s.last.label == d.label and iou(s.box(), d.box) >= NEAR
                for k, s in enumerate(self.states)
            )
        )

    def _remember(self, look: Look) -> None:
        """Blend the look of each clearly seen object. People are never compared by look."""
        for s in self.states:
            if (
                s.observed
                and s.last.confidence >= self.start_confidence
                and s.last.label.strip().casefold() not in EXCLUDED
                and (seen := look(s.last.box)) is not None
            ):
                s.look = seen if s.look is None else KEEP * s.look + (1 - KEEP) * seen

    def _continue(self, t: float, weak: list[Detection], look: Look | None) -> None:
        """Match weak detections to confirmed tracks that nothing stronger matched."""
        pairs = []
        for i, state in enumerate(self.states):
            if state.observed or state.hits < 2:
                continue
            box = state.box()
            for j, d in enumerate(weak):
                if (
                    d.label == state.last.label
                    and (score := iou(box, d.box)) >= self.weak_iou
                    and not self._differs(i, d, score, look)
                ):
                    pairs.append((-score, i, j))
        used = set()
        for _, i, j in sorted(pairs):
            if not self.states[i].observed and j not in used:
                self.states[i].correct(weak[j], t)
                used.add(j)

    def update(
        self,
        t: float,
        detections: list[Detection] | None,
        roi: Box | None = None,
        move: Move | None = None,
        look: Look | None = None,
    ) -> list[Track]:
        """None advances predictions only. An empty list counts as a missed observation.

        move is the camera motion since the last update, if known. look gives a unit vector
        for what a box shows, so that a track does not jump to a different object.
        """
        dt = 0.0 if self.time is None else t - self.time
        if dt < 0:
            raise ValueError("Nonmonotonic tracking time")
        self.time = t
        self.states = [s for s in self.states if t - s.seen <= self.max_age]
        for s in self.states:
            if move:
                s.move(move)
            s.predict(dt, self.motion)
        self.motion = None
        if detections is not None:
            weak = [d for d in detections if d.confidence < self.start_confidence]
            if weak:
                detections = [d for d in detections if d.confidence >= self.start_confidence]
            pairs = []
            for i, s in enumerate(self.states):
                box = s.box()
                for j, d in enumerate(detections):
                    if (
                        d.label == s.last.label
                        and (score := iou(box, d.box)) >= GATE
                        and not self._differs(i, d, score, look)
                    ):
                        if self.flow and s.misses:
                            # Favor uninterrupted matches during same-class overlap.
                            score *= 0.9**s.misses
                        pairs.append((-score, i, j))
            used = set()
            for _, i, j in sorted(pairs):
                state = self.states[i]
                if not state.observed and j not in used:
                    state.correct(detections[j], t)
                    used.add(j)
            if self.recover_overlap or self.recover_last_observation:
                self._recover(t, detections, used)
            if weak:
                self._continue(t, weak, look)
            for s in self.states:
                if not s.observed and covered(s.box(), roi):
                    s.misses += 1
            visible = [s for s in self.states if s.observed]

            def retained(s: _State) -> bool:
                if s.hits < 2:
                    return not s.misses
                occluded = (
                    self.flow
                    and s.misses >= 3
                    and any(
                        other.last.label == s.last.label and iou(s.box(), other.box()) >= 0.3
                        for other in visible
                    )
                )
                return s.misses < max(self.confirmed_miss_limit, 5 if occluded else 0)

            self.states = [s for s in self.states if retained(s)]
            for j, d in enumerate(detections):
                if j not in used and len(self.states) < 256:
                    self.uid += 1
                    self.states.append(_State(self.uid, d, t))
            if look:
                self._remember(look)
        return [s.snapshot(t) for s in self.states if not self.hide_stale or s.misses < 3]
