from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Protocol

import numpy as np
import yaml
from numpy.typing import NDArray

Image = NDArray[np.uint8]
EXCLUDED = {"person", "people", "human", "face", "pedestrian"}
PROFILES = ("local_4gb", "cpu", "a100", "endurance")
POLICIES = ("full", "fixed", "motion", "memory", "uncertainty", "resource", "learned")


@dataclass(frozen=True)
class Settings:
    device: str
    precision: str
    width: int
    height: int
    size: int
    confidence: float
    buffer: int
    tracking: bool = False
    policy: str = "full"
    interval: int = 5
    refresh_ms: int = 500
    motion_threshold: float = 0.02
    memory_capacity: int = 512
    history_capacity: int = 10000
    reid_seconds: int = 30
    retention_hours: int = 168
    budget_hz: float = 10
    compute_ms: int = 600
    min_free_mib: int = 512
    uncertainty: float = 0.18
    roi: bool = False
    recovery: bool = False
    selective_recovery: bool = False
    crop_model: str | None = None
    appearance: str = "color"
    embedding_budget: int = 2
    match_calibration: str | None = None
    min_match_confidence: float = 0.80
    value_model: str | None = None
    ablate: str = "none"
    async_inference: bool = False
    deadline_ms: int = 250
    deadline_aware: bool = False
    event_driven: bool = False
    flow: bool = False
    long_reid_hours: int = 0
    robust_memory: bool = False
    defer_identity: bool = False
    fast_retrieval: bool = False
    gallery_size: int = 0
    gallery_threshold: float = 0.96
    keep_confidence: float | None = None
    fixed_camera: bool = False
    narrate_after: float = 2.0

    def __post_init__(self) -> None:
        if type(self.selective_recovery) is not bool or (self.selective_recovery and self.recovery):
            raise ValueError(
                "selective_recovery must be boolean and cannot be combined with recovery"
            )
        if self.crop_model is not None and (
            not self.selective_recovery
            or not isinstance(self.crop_model, str)
            or not self.crop_model.strip()
        ):
            raise ValueError("A crop model requires --selective-recovery and a nonempty path")
        if type(self.recovery) is not bool:
            raise ValueError("recovery must be boolean")
        if type(self.flow) is not bool:
            raise ValueError("flow must be boolean")
        if type(self.async_inference) is not bool:
            raise ValueError("async_inference must be boolean")
        if type(self.event_driven) is not bool or (self.event_driven and not self.async_inference):
            raise ValueError("event_driven requires async_inference and a boolean value")
        if type(self.deadline_aware) is not bool or (
            self.deadline_aware and (not self.async_inference or self.policy != "resource")
        ):
            raise ValueError("deadline_aware requires async_inference and the resource policy")
        if self.policy == "learned":
            if not isinstance(self.value_model, str) or not self.value_model.strip():
                raise ValueError("The learned policy requires --value-model")
        elif self.value_model is not None:
            raise ValueError("A value model requires the learned policy")
        if type(self.roi) is not bool or (self.roi and self.policy != "resource"):
            raise ValueError("ROI requires the resource policy")
        if type(self.defer_identity) is not bool or (
            self.defer_identity and not self.robust_memory
        ):
            raise ValueError("defer_identity must be boolean and requires robust_memory")
        if type(self.fast_retrieval) is not bool or (
            self.fast_retrieval and not self.robust_memory
        ):
            raise ValueError("fast_retrieval must be boolean and requires robust_memory")
        if type(self.robust_memory) is not bool or (
            self.robust_memory
            and (not self.long_reid_hours or self.gallery_size or self.appearance == "hybrid")
        ):
            raise ValueError(
                "robust_memory requires long_reid_hours and color or adaptive without gallery samples"
            )
        if self.appearance not in ("color", "hybrid", "adaptive"):
            raise ValueError("Invalid appearance mode")
        if (
            type(self.min_match_confidence) not in (int, float)
            or not 0 < self.min_match_confidence <= 1
        ):
            raise ValueError("min_match_confidence must be in (0,1]")
        if self.match_calibration is not None:
            if not isinstance(self.match_calibration, str) or not self.match_calibration.strip():
                raise ValueError("Expected a match calibration path")
            if self.appearance == "hybrid" or self.gallery_size:
                raise ValueError(
                    "Match calibration requires color or adaptive without gallery samples"
                )
        elif self.min_match_confidence != 0.80:
            raise ValueError("Set --match-calibration to use --min-match-confidence")
        if self.ablate not in ("none", "motion", "local", "memory", "uncertainty", "pressure") or (
            self.ablate != "none" and self.policy != "resource"
        ):
            raise ValueError("Invalid resource policy ablation")
        if (
            type(self.gallery_threshold) not in (int, float)
            or not 0.8 <= self.gallery_threshold <= 1
        ):
            raise ValueError("gallery_threshold must be in [0.8,1]")
        for key, high in (("budget_hz", 240), ("uncertainty", 2)):
            value = getattr(self, key)
            if type(value) not in (int, float) or not 0 < value <= high:
                raise ValueError(f"{key} must be in (0,{high}]")
        if type(self.tracking) is not bool or self.policy not in POLICIES:
            raise ValueError("Invalid tracking or policy")
        if type(self.motion_threshold) not in (float, int) or not 0 < self.motion_threshold <= 1:
            raise ValueError("motion_threshold must be in (0,1]")
        if self.device not in ("auto", "cpu", "cuda") or self.precision not in ("fp32", "fp16"):
            raise ValueError("Invalid device or precision")
        for key, low, high in (
            ("width", 1, 8192),
            ("height", 1, 8192),
            ("size", 320, 640),
            ("buffer", 1, 16),
            ("interval", 1, 10000),
            ("refresh_ms", 1, 60000),
            ("deadline_ms", 1, 60000),
            ("memory_capacity", 1, 4096),
            ("history_capacity", 1, 1000000),
            ("reid_seconds", 1, 3600),
            ("long_reid_hours", 0, 8760),
            ("embedding_budget", 0, 8),
            ("gallery_size", 0, 8),
            ("retention_hours", 1, 8760),
            ("compute_ms", 1, 1000),
            ("min_free_mib", 0, 1000000),
        ):
            x = getattr(self, key)
            if type(x) is not int or not low <= x <= high:
                raise ValueError(f"{key} must be an integer in [{low}, {high}]")
        if self.size % 32:
            raise ValueError("size must be a multiple of 32")
        if type(self.confidence) not in (int, float) or not 0 < self.confidence <= 1:
            raise ValueError("confidence must be in (0,1]")
        if type(self.fixed_camera) is not bool:
            raise ValueError("fixed_camera must be boolean")
        if type(self.narrate_after) not in (int, float) or not 0 <= self.narrate_after <= 60:
            raise ValueError("narrate_after must be in [0,60]")
        if self.keep_confidence is not None and (
            type(self.keep_confidence) not in (int, float)
            or not 0 < self.keep_confidence < self.confidence
        ):
            raise ValueError("keep_confidence must be above 0 and below confidence")

    @property
    def detector_confidence(self) -> float:
        """Lowest score the detector reports. The tracker separates weak detections."""
        return self.confidence if self.keep_confidence is None else self.keep_confidence


def settings(profile: str, config: Path | None = None, **overrides: object) -> Settings:
    if profile not in PROFILES:
        raise ValueError("Unknown hardware profile")
    base = yaml.safe_load(
        files("perceptloop").joinpath(f"configs/hardware/{profile}.yaml").read_text()
    )
    if config:
        extra = yaml.safe_load(config.read_text(encoding="utf-8"))
        if not isinstance(extra, dict) or extra.keys() - Settings.__dataclass_fields__.keys():
            raise ValueError("Expected a mapping of known profile keys")
        base.update(extra)
    return Settings(**(base | {k: v for k, v in overrides.items() if v is not None}))


@dataclass(frozen=True)
class Frame:
    index: int
    ready: float
    image: Image


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    label: str
    confidence: float
    embedding: bytes | Callable[[], bytes | None] | None = None


class Detector(Protocol):
    device: str
    precision: str

    def predict(self, image: Image) -> list[Detection]: ...
    def memory(self) -> dict[str, float]: ...
