from dataclasses import dataclass

import cv2

from .core import Image, Settings
from .tracking import Box
from .value import ValueModel, vector


@dataclass(frozen=True)
class Load:
    queue_fraction: float = 0.0
    free_mib: float | None = None
    gpu_pct: float | None = None
    busy: bool = False
    age_ms: float = 0.0
    flow_uncertain: bool = False
    primary_budget_ms: float = 0.0


def focus(image: Image, cell: int) -> Box:
    """Center a 40% window on the most changed of 16 by 9 tiles."""
    h, w = image.shape[:2]
    ch, cw = max(1, round(0.4 * h)), max(1, round(0.4 * w))
    y, x = divmod(cell, 16)
    left = max(0, min(w - cw, round((x + 0.5) * w / 16 - cw / 2)))
    top = max(0, min(h - ch, round((y + 0.5) * h / 9 - ch / 2)))
    return left, top, left + cw, top + ch


@dataclass(frozen=True)
class Decision:
    detect: bool
    reason: str
    motion: float | None
    gap_ms: float
    roi: Box | None = None
    demand: str | None = None
    uncertainty: float = 0.0
    cost_ms: float = 0.0
    spacing_ms: float = 0.0
    pressure: str | None = None
    full_gap_ms: float = 0.0
    local_fraction: float | None = None
    predicted_gain: float | None = None


class Scheduler:
    """Compare motion against the last detector input so slow changes accumulate."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.model = ValueModel.load(cfg.value_model) if cfg.value_model else None
        self.credit_ms = 0.0
        self.last_index = -1
        self.last_time = 0.0
        self.reference: Image | None = None
        self.last_full = 0.0
        self.cost = 0.0

    def observe(self, ms: float) -> None:
        self.cost = ms if not self.cost else 0.8 * self.cost + 0.2 * ms

    def spacing(self, load: Load) -> tuple[float, str | None]:
        cfg = self.cfg
        base = max(1000 / cfg.budget_hz, 1000 * self.cost / cfg.compute_ms)
        if cfg.ablate != "pressure":
            if load.free_mib is not None and load.free_mib < cfg.min_free_mib:
                return max(base, cfg.refresh_ms), "vram"
            if load.queue_fraction >= 0.5:
                return base * 2, "queue"
            if load.gpu_pct is not None and load.gpu_pct >= 95:
                return base * 1.5, "gpu"
        return base, None

    def decide(
        self,
        index: int,
        t: float,
        image: Image,
        risk: str | None = None,
        *,
        uncertainty: float = 0.0,
        load: Load | None = None,
    ) -> Decision:
        cfg = self.cfg
        resource = cfg.policy in ("resource", "learned")
        spacing, pressure = self.spacing(load or Load()) if resource else (0.0, None)
        full_gap = 1000 * (t - self.last_full) if self.last_index >= 0 else 0.0
        if cfg.async_inference and load:
            gap_ms = 1000 * (t - self.last_time) if self.last_index >= 0 else 0.0
            late = load.queue_fraction > 0 and load.age_ms + self.cost > cfg.deadline_ms
            if cfg.deadline_aware and load.primary_budget_ms:
                # When even a fresh frame cannot fit, keep sampling to detect recovery.
                late = (
                    load.age_ms + min(load.primary_budget_ms, cfg.deadline_ms * 0.9)
                    > cfg.deadline_ms
                )
            if load.busy or (late and self.last_index >= 0 and full_gap < cfg.refresh_ms):
                return Decision(
                    False,
                    "busy" if load.busy else "defer_latency",
                    None,
                    gap_ms,
                    uncertainty=uncertainty,
                    cost_ms=self.cost,
                    spacing_ms=spacing,
                    pressure=pressure,
                    full_gap_ms=full_gap,
                )
        motion = None
        thumb = None
        local = False
        cell = 0
        local_fraction = None
        if self.cfg.policy in ("motion", "memory", "resource", "learned"):
            thumb = cv2.cvtColor(
                cv2.resize(image, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
            )
            if self.reference is not None:
                changed = cv2.absdiff(thumb, self.reference) > 20
                motion = float(changed.mean())
                if self.cfg.policy in ("memory", "resource", "learned") and cfg.ablate != "local":
                    tiles = changed.reshape(9, 6, 16, 6).sum(axis=(1, 3))
                    cell = int(tiles.argmax())
                    local_fraction = float(tiles.max() / 36)
                    local = bool(tiles.max() >= 14)
        gap = 1000 * (t - self.last_time) if self.last_index >= 0 else 0.0
        gain = None
        if self.cfg.policy == "full":
            reason = "full"
        elif self.last_index < 0:
            reason = "initial"
        elif full_gap + 1e-6 >= self.cfg.refresh_ms:
            reason = "refresh"
        elif cfg.flow and resource and load and load.flow_uncertain and cfg.ablate != "uncertainty":
            reason = "flow_uncertain"
        elif self.model:
            gain = self.model.predict(
                vector(motion or 0.0, local_fraction or 0.0, gap, uncertainty, bool(risk))
            )
            # Reuse at most half an interval saved by a previous deferral.
            if pressure:
                self.credit_ms = 0.0
            else:
                spacing = max(
                    1000 * self.cost / cfg.compute_ms, spacing - min(self.credit_ms, spacing / 2)
                )
            if gain >= self.model.threshold:
                reason = "value"
            elif gap + 1e-6 >= 1.5 * spacing:
                reason = "value_timeout"
            else:
                reason = "predict"
        elif self.cfg.policy == "fixed" and index - self.last_index >= self.cfg.interval:
            reason = "interval"
        elif (
            cfg.policy in ("memory", "resource")
            and cfg.ablate != "memory"
            and risk
            and gap >= min(100, self.cfg.refresh_ms / 2) - 1e-6
        ):
            reason = risk
        elif (
            cfg.policy in ("resource", "uncertainty")
            and cfg.ablate != "uncertainty"
            and uncertainty >= cfg.uncertainty
        ):
            reason = "uncertainty"
        elif cfg.ablate != "motion" and motion is not None and motion >= self.cfg.motion_threshold:
            reason = "motion"
        elif local:
            reason = "local_change"
        else:
            reason = "predict"
        demand = reason
        mandatory = reason in ("initial", "refresh", "full")
        roi = None
        if resource and not mandatory and reason != "predict" and gap + 1e-6 < spacing:
            reason = "defer_" + (pressure or "budget")
        detect = reason == demand and reason != "predict"
        if detect:
            if self.model:
                self.credit_ms = (
                    0.0
                    if mandatory or pressure
                    else min(500 / cfg.budget_hz, max(0.0, gap - spacing))
                )
            self.last_index, self.last_time = index, t
            if (
                cfg.roi
                and not mandatory
                and local
                and reason in ("motion", "local_change", "uncertainty")
                and motion is not None
                and motion < 0.12
                and full_gap + spacing <= cfg.refresh_ms + 1e-6
                and thumb is not None
                and self.reference is not None
            ):
                roi = focus(image, cell)
                x, y, r, b = roi
                h, w = image.shape[:2]
                rows = slice(round(y * 54 / h), round(b * 54 / h))
                cols = slice(round(x * 96 / w), round(r * 96 / w))
                self.reference[rows, cols] = thumb[rows, cols]
            else:
                self.last_full = t
                self.reference = thumb
        return Decision(
            detect,
            reason,
            motion,
            gap,
            roi,
            demand,
            uncertainty,
            self.cost,
            spacing,
            pressure,
            full_gap,
            local_fraction,
            gain,
        )
