import logging
import os
import platform
import subprocess
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import cv2
import numpy as np

from .core import EXCLUDED, Detection, Detector, Image, Settings
from .tracking import Box, iou


def detect_region(detector: Detector, image: Image, roi: Box | None) -> list[Detection]:
    if roi is None:
        return detector.predict(image)
    x, y, r, b = roi
    result = []
    h, w = image.shape[:2]
    for d in detector.predict(image[y:b, x:r]):
        left, top, right, bottom = d.box
        # Reject truncated objects at artificial crop boundaries.
        if (
            (x and left <= 1)
            or (y and top <= 1)
            or (r < w and right >= r - x - 1)
            or (b < h and bottom >= b - y - 1)
        ):
            continue
        result.append(
            Detection(
                (left + x, top + y, right + x, bottom + y), d.label, d.confidence, d.embedding
            )
        )
    return result


def recovery_box(image: Image) -> Box | None:
    h, w = image.shape[:2]
    side = min(h, w)
    if side < 32 or max(h, w) < 1.25 * side:
        return None
    x, y = (w - side) // 2, (h - side) // 2
    return (x, y, x + side, y + side)


def supplement(
    detector: Detector,
    image: Image,
    primary: list[Detection],
    box: Box,
    *,
    require_interior: bool = False,
) -> list[Detection]:
    """Full-frame observations take precedence. Only add distinct non-person boxes."""
    merged = primary.copy()
    for d in sorted(detect_region(detector, image, box), key=lambda d: -d.confidence):
        if len(merged) >= 300:
            break
        if require_interior:
            # Off-center crops can end at the physical image edge. A partial
            # view there must not replace an established appearance reference.
            x, y, r, b = d.box
            h, w = image.shape[:2]
            if min(x, y, w - r, h - b) <= 1:
                continue
        if d.label.strip().casefold() in EXCLUDED:
            continue
        if any(iou(d.box, p.box) >= (0.3 if p.label == d.label else 0.7) for p in merged):
            continue
        merged.append(d)
    return merged


def pool_feature(grid: np.ndarray, box: Box, shape: tuple[int, int]) -> bytes | None:
    """Pool one SSDLite feature region and L2-normalize it on the CPU."""
    h, w = shape
    _, gh, gw = grid.shape
    x, y, r, b = box
    region = grid[
        :,
        max(0, y * gh // h) : max(0, (b * gh + h - 1) // h),
        max(0, x * gw // w) : max(0, (r * gw + w - 1) // w),
    ]
    if not region.size:
        return None
    v = region.mean(axis=(1, 2))
    norm = float(np.linalg.norm(v))
    return (v / norm).astype("<f4").tobytes() if norm > 0 and np.isfinite(norm) else None


def doctor() -> dict[str, Any]:
    result = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
    }
    for name in (
        "numpy",
        "torch",
        "torchvision",
        "onnx",
        "onnxruntime",
        "onnxruntime-gpu",
        "perceptloop",
    ):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "absent"
    try:
        result["nvidia_smi"] = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total,memory.free",
                    "--format=csv",
                ],
                timeout=5,
                text=True,
            )
            .strip()
            .splitlines()
        )
    except (OSError, subprocess.SubprocessError):
        result["nvidia_smi"] = None
    try:
        import torch

        result.update(cuda_available=torch.cuda.is_available(), torch_cuda=torch.version.cuda)
        if torch.cuda.is_available():
            result.update(
                gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability()
            )
    except (ImportError, OSError, RuntimeError) as exc:
        result["torch_error"] = str(exc)
    return result


def select_device(request: str, available: bool) -> str:
    if request == "cuda" and not available:
        logging.warning("CUDA unavailable, falling back to CPU")
    return "cuda" if available and request != "cpu" else "cpu"


class MockDetector:
    device = "cpu"
    precision = "mock"

    def predict(self, image: Image) -> list[Detection]:
        h, w = image.shape[:2]
        return [Detection((w // 4, h // 4, 3 * w // 4, 3 * h // 4), "mock", 1.0)]

    def memory(self) -> dict[str, float]:
        return {}


class SSDLite:
    cuda_byte_upload: bool = False

    def __init__(self, cfg: Settings, *, cuda_byte_upload: bool = False) -> None:
        import torch
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        self.torch = torch
        self.cuda_byte_upload = cuda_byte_upload
        self.hybrid = cfg.appearance in ("hybrid", "adaptive")
        self.adaptive = cfg.appearance == "adaptive"
        self.device = select_device(cfg.device, torch.cuda.is_available())
        self.precision = cfg.precision if self.device == "cuda" else "fp32"
        torch.hub.set_dir(os.getenv("PERCEPTLOOP_CACHE", ".cache"))
        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        self.labels = weights.meta["categories"]
        self.model = ssdlite320_mobilenet_v3_large(
            weights=weights, score_thresh=cfg.detector_confidence
        ).eval()
        if cfg.size != 320:
            logging.warning("Experimental SSD transform size %d, trained at 320", cfg.size)
            self.model.transform.fixed_size = (cfg.size, cfg.size)
        if self.device == "cuda":
            try:
                torch.cuda.reset_peak_memory_stats()
                self.model.to(self.device)
            except torch.cuda.OutOfMemoryError:
                self._fallback()

    def _fallback(self) -> None:
        logging.warning("CUDA out of memory, continuing on CPU FP32")
        self.device, self.precision = "cpu", "fp32"
        self.model.cpu()
        self.torch.cuda.empty_cache()

    def predict(self, image: Image) -> list[Detection]:
        try:
            return self._forward(image)
        except self.torch.cuda.OutOfMemoryError:
            if self.device != "cuda":
                raise
        self._fallback()
        return self._forward(image)

    def _forward(self, image: Image) -> list[Detection]:
        torch = self.torch
        with torch.inference_mode():
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pixels = torch.from_numpy(rgb).permute(2, 0, 1)
            if self.cuda_byte_upload and self.device == "cuda":
                x = pixels.to(self.device).to(dtype=torch.float32)
            else:
                x = pixels.to(self.device, dtype=torch.float32)
            x.div_(255)
            maps = []
            hook = None
            if self.hybrid:
                hook = self.model.backbone.register_forward_hook(
                    lambda _m, _inputs, outputs: maps.append(
                        next(iter(outputs.values()))[0].detach()
                    )
                )
            try:
                with torch.autocast(self.device, enabled=self.precision == "fp16"):
                    out = self.model([x])[0]
            finally:
                if hook is not None:
                    hook.remove()
            boxes = out["boxes"].round().int().cpu().tolist()
            labels = out["labels"].cpu().tolist()
            scores = out["scores"].cpu().tolist()
            grid = (
                maps[0].float().cpu().numpy()
                if maps and any(self.labels[i] != "person" for i in labels)
                else None
            )
            if self.device == "cuda":
                torch.cuda.synchronize()
            return [
                Detection(
                    tuple(box),
                    self.labels[label],
                    score,
                    (
                        partial(pool_feature, grid, tuple(box), image.shape[:2])
                        if self.adaptive
                        else pool_feature(grid, tuple(box), image.shape[:2])
                    )
                    if grid is not None and self.labels[label] != "person"
                    else None,
                )
                for box, label, score in zip(boxes, labels, scores, strict=True)
            ]

    def memory(self) -> dict[str, float]:
        if self.device != "cuda":
            return {}
        cuda = self.torch.cuda
        return {
            k: v / 2**20
            for k, v in {
                "allocated_mib": cuda.memory_allocated(),
                "reserved_mib": cuda.memory_reserved(),
                "peak_allocated_mib": cuda.max_memory_allocated(),
                "peak_reserved_mib": cuda.max_memory_reserved(),
            }.items()
        }
