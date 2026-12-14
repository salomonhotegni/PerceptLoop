"""Data-only ridge and spline estimates of four-frame detection gain."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

FEATURES = ("bias", "motion", "local", "gap", "risk", "memory", "motion_gap", "risk_gap")
KNOTS = ((1, 0.02), (1, 0.1), (2, 0.4), (3, 0.25), (3, 0.5), (4, 0.18))
SPLINE_FEATURES = FEATURES + tuple(f"{FEATURES[i]}_above_{k}" for i, k in KNOTS)


def spline(x: tuple[float, ...]) -> tuple[float, ...]:
    return x + tuple(max(0.0, x[i] - k) for i, k in KNOTS)


def vector(
    motion: float, local: float, gap_ms: float, uncertainty: float, memory: bool
) -> tuple[float, ...]:
    gap = min(1.0, gap_ms / 500)
    risk = min(1.0, uncertainty)
    return (1.0, motion, local, gap, risk, float(memory), motion * gap, risk * gap)


@dataclass(frozen=True)
class ValueModel:
    weights: tuple[float, ...]
    threshold: float
    nonlinear: bool = False

    @classmethod
    def load(cls, path: str) -> "ValueModel":
        with Path(path).open("rb") as f:
            raw = f.read(8193)
        if len(raw) > 8192:
            raise ValueError("Oversized value model")
        data = json.loads(raw)
        if (
            not isinstance(data, dict)
            or type(data.get("schema")) is not int
            or data["schema"] not in (1, 2)
        ):
            raise ValueError("Incompatible value model")
        features = SPLINE_FEATURES if data["schema"] == 2 else FEATURES
        if data.get("features") != list(features):
            raise ValueError("Incompatible value model")
        weights = data.get("weights")
        threshold = data.get("threshold")
        if (
            not isinstance(weights, list)
            or len(weights) != len(features)
            or any(
                type(x) not in (int, float) or not -100 <= x <= 100 for x in [*weights, threshold]
            )
            or abs(threshold) > 1
        ):
            raise ValueError("Invalid value model parameters")
        return cls(tuple(weights), threshold, data["schema"] == 2)

    def predict(self, features: tuple[float, ...]) -> float:
        if self.nonlinear:
            features = spline(features)
        return max(
            -1.0, min(1.0, math.fsum(w * x for w, x in zip(self.weights, features, strict=True)))
        )
