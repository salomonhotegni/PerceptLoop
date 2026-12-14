"""Batch-one offline object encoders. No frame or vector persistence."""

import os
from pathlib import Path

import cv2
import numpy as np

from .core import Image
from .memory import EXCLUDED
from .tracking import Box

DIMENSIONS = {"mobile": 576, "shuffle": 1024}


def crop(image: Image, box: Box, label: str) -> Image | None:
    if label.strip().casefold() in EXCLUDED:
        return None
    x, y, r, b = box
    patch = image[max(y, 0) : max(b, 0), max(x, 0) : max(r, 0)]
    if not patch.size or min(patch.shape[:2]) < 6:
        return None
    return cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)


def normalize(values: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm <= 0:
        return None
    return (values / norm).astype("<f4")


class CropEncoder:
    """ImageNet classification features before the classifier, L2 normalized on CPU."""

    def __init__(self, name: str, device: str) -> None:
        if name not in DIMENSIONS or device not in ("cpu", "cuda"):
            raise ValueError("Invalid encoder or device")
        import torch
        from torchvision import models

        torch.hub.set_dir(os.getenv("PERCEPTLOOP_CACHE", ".cache"))
        if name == "mobile":
            weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            model = models.mobilenet_v3_small(weights=weights)
            model.classifier = torch.nn.Identity()
        else:
            weights = models.ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1
            model = models.shufflenet_v2_x0_5(weights=weights)
            model.fc = torch.nn.Identity()
        self.checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[1]
        self.name = name
        self.torch = torch
        self.device = device
        self.transform = weights.transforms()
        self.model = model.eval().to(device)

    def encode(self, image: Image, box: Box, label: str) -> np.ndarray | None:
        rgb = crop(image, box, label)
        if rgb is None:
            return None
        torch = self.torch
        with torch.inference_mode():
            # Square resize retains the complete box rather than cropping its edges.
            size = self.transform.crop_size[0]
            patch = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
            tensor = torch.from_numpy(patch).permute(2, 0, 1).float().div_(255)
            mean = tensor.new_tensor(self.transform.mean)[:, None, None]
            std = tensor.new_tensor(self.transform.std)[:, None, None]
            x = tensor.sub_(mean).div_(std).unsqueeze(0).to(self.device)
            vector = self.model(x)[0].cpu().numpy()
            if self.device == "cuda":
                torch.cuda.synchronize()
        if vector.shape != (DIMENSIONS[self.name],):
            raise RuntimeError("Unexpected embedding shape")
        return normalize(vector)
