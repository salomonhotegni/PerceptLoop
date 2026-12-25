"""YOLOX on ONNX Runtime, using the official ONNX files (Apache-2.0, Megvii, COCO classes).

The steps around the network follow the official ONNX demo with three differences: the resized
image is not rounded to whole pixel values, suppression uses the IoU of 0.65 from the YOLOX
evaluation settings, and boxes are clipped to the image and rounded. cpp/src/yolox.cpp must
match this module.
"""

import hashlib
import logging
import os
import re
import sys
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import cv2
import numpy as np

from .core import Detection, Image, Settings
from .inference import select_device

RELEASE = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0"
SHA256 = {
    "nano": "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
    "tiny": "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
    "s": "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    "m": "21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f",
    "l": "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411",
}
MODELS = ("tiny", "s", "m", "l")  # The models scored in docs/kitti.md.
NAMES = tuple(
    """person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,
stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,
umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,
skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,
sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,
toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,
clock,vase,scissors,teddy bear,hair drier,toothbrush""".replace("\n", "").split(",")
)
LONG_SIDE, STRIDES, NMS_IOU, TOP_K = 640, (8, 16, 32), 0.65, 300


def parse_input(text: str) -> tuple[int, int]:
    """Height and width from "WIDTHxHEIGHT"."""
    match = re.fullmatch(r"(\d{1,4})x(\d{1,4})", text)
    width, height = map(int, match.groups()) if match else (0, 0)
    if not width or not height or width % 32 or height % 32 or max(width, height) > 4096:
        raise ValueError(
            "The network input must be WIDTHxHEIGHT in multiples of 32, such as 640x384"
        )
    return height, width


def fit_input(shape: tuple[int, int]) -> tuple[int, int]:
    """Smallest input that holds the image with its longer side scaled to 640."""
    longest = max(shape)
    height, width = (-(-n * LONG_SIDE // (longest * 32)) * 32 for n in shape)
    return height, width


def preprocess(image: Image, size: tuple[int, int]) -> np.ndarray:
    """BGR from 0 to 255 in the top left corner of a gray height x width image."""
    ratio = min(size[0] / image.shape[0], size[1] / image.shape[1])
    h, w = (max(1, int(n * ratio)) for n in image.shape[:2])
    out = np.full((*size, 3), 114, np.float32)
    out[:h, :w] = cv2.resize(image.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return out.transpose(2, 0, 1)[None]


def suppress(boxes: np.ndarray, scores: np.ndarray, overlap: float) -> list[int]:
    order, keep = list(np.argsort(-scores, kind="stable")), []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order:
        i = order.pop(0)
        keep.append(i)
        rest = np.array(order, dtype=int)
        low = np.maximum(boxes[i, :2], boxes[rest, :2])
        high = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        joint = np.prod(np.clip(high - low, 0, None), axis=1)
        with np.errstate(invalid="ignore"):  # Like torchvision, keep zero-area pairs (0 / 0).
            order = list(rest[~(joint / (area[i] + area[rest] - joint) > overlap)])
    return keep


@lru_cache(maxsize=8)
def anchors(size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Grid position and stride of each output row."""
    grids, strides = [], []
    for stride in STRIDES:
        y, x = np.mgrid[: size[0] // stride, : size[1] // stride]
        grids.append(np.stack([x.ravel(), y.ravel()], 1))
        strides.append(np.full((x.size, 1), stride))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)


def postprocess(
    output: np.ndarray, size: tuple[int, int], shape: tuple[int, int], threshold: float
) -> list[tuple[tuple[int, int, int, int], int, float]]:
    """Rows of box, class index and score, best first."""
    grid, stride = anchors(size)
    center = (output[:, :2] + grid) * stride
    extent = np.exp(output[:, 2:4]) * stride
    ratio = np.float32(min(size[0] / shape[0], size[1] / shape[1]))
    boxes = np.hstack([center - extent / 2, center + extent / 2]) / ratio
    boxes = np.clip(boxes, 0, np.array([shape[1], shape[0]] * 2, np.float32))
    scores = output[:, 4:5] * output[:, 5:]
    rows = []
    for label in np.flatnonzero((scores > threshold).any(axis=0)).tolist():
        index = np.flatnonzero(scores[:, label] > threshold)
        index = index[np.argsort(-scores[index, label], kind="stable")][:TOP_K]
        for i in suppress(boxes[index], scores[index, label], NMS_IOU):
            rows.append((boxes[index[i]], label, float(scores[index[i], label])))
    rows.sort(key=lambda r: -r[2])
    return [(tuple(int(v) for v in np.rint(b)), label, s) for b, label, s in rows[:TOP_K]]


def free_batch(graph: Any) -> None:
    """Accept any batch size in a graph traced with one image.

    Exporting with dynamic axes instead adds shape arithmetic, which runs on the CPU.
    """
    from onnx import numpy_helper

    constants = {t.name: t for t in graph.graph.initializer}
    for node in graph.graph.node:
        if node.op_type == "Constant":
            constants[node.output[0]] = node.attribute[0].t
    for node in graph.graph.node:
        if node.op_type == "Reshape":
            tensor = constants[node.input[1]]
            shape = numpy_helper.to_array(tensor).copy()
            if shape[0] not in (0, 1):
                raise ValueError(f"{node.name} does not keep the batch dimension")
            shape[0] = 0  # copy the size from the input
            tensor.CopyFrom(numpy_helper.from_array(shape, tensor.name))
    for value in (*graph.graph.input, *graph.graph.output):
        value.type.tensor_type.shape.dim[0].dim_param = "batch"
    del graph.graph.value_info[:]


def prepare(data: bytes, name: str) -> bytes:
    """Free the batch size, height and width of a released file and add the class names.

    The released files accept one image of one size, but YOLOX is fully convolutional. The
    weights do not change.
    """
    import onnx

    model = onnx.load_model_from_string(data)
    free_batch(model)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_param, dims[3].dim_param = "height", "width"
    model.graph.output[0].type.tensor_type.shape.dim[1].dim_param = "anchors"
    for key, value in {
        "source": f"YOLOX-{name} 0.1.1rc0, Apache-2.0, Megvii",
        "model": "yolox",
        "input": "BGR, 0 to 255, aspect ratio kept, padded with 114, NCHW float32",
        "labels": "\n".join(NAMES),
    }.items():
        item = model.metadata_props.add()
        item.key, item.value = key, value
    return model.SerializeToString()


def fetch(url: str, folder: str, digest: str) -> bytes:
    """A released file from the cache, downloaded on first use. The digest is always checked."""
    path = Path(os.getenv("PERCEPTLOOP_CACHE", ".cache")) / folder / url.rsplit("/", 1)[1]
    cached = path.exists()
    if cached:
        data = path.read_bytes()
    else:
        logging.info("Downloading %s to %s", url, path)
        with urlopen(url, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(
            f"{path} is not the released file. Delete it to download it again"
            if cached
            else f"The download of {path.name} is incomplete or changed. Try again"
        )
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        try:
            part.write_bytes(data)
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
    return data


def released(name: str) -> bytes:
    return fetch(f"{RELEASE}/yolox_{name}.onnx", "yolox", SHA256[name])


def cpu_limit() -> int:
    """Threads for a process that may use only some CPUs, or 0 for ONNX Runtime's default.

    The default starts a thread on every physical core, even outside the allowed CPUs.
    """
    allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
    return allowed if allowed < (os.cpu_count() or 1) else 0


class OnnxDetector:
    """Runs a released model file in FP32 on CPU or CUDA."""

    precision = "fp32"
    title = feed = ""  # Name in messages, name of the network input.

    def __init__(self, cfg: Settings) -> None:
        if cfg.appearance != "color":
            raise ValueError(f"{self.title} has no appearance features. Use --appearance color")
        try:
            import onnx  # noqa: F401
            import onnxruntime
        except ImportError as exc:
            raise ImportError(
                f'{self.title} needs ONNX Runtime: pip install "perceptloop[yolox]", '
                'or "perceptloop[yolox-cuda]" for an NVIDIA GPU. '
                "To use SSDLite on PyTorch instead, add --backend ssdlite"
            ) from exc
        self.runtime = onnxruntime
        self.confidence = cfg.detector_confidence
        if cfg.precision == "fp16":
            logging.warning("The %s backend runs in FP32", self.title)
        built = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
        self.device = select_device(cfg.device, built)
        if self.device == "cuda":
            with redirect_stdout(sys.stderr):  # The result JSON goes to stdout.
                onnxruntime.preload_dlls()
        try:
            self._open()
        except RuntimeError as exc:
            if self.device != "cuda":
                raise
            self._fallback(str(exc))

    def _model(self) -> bytes:
        raise NotImplementedError

    def _open(self) -> None:
        options = self.runtime.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = cpu_limit()
        providers = ["CPUExecutionProvider"]
        if self.device == "cuda":
            providers.insert(0, "CUDAExecutionProvider")
        model = self._model()
        try:
            with redirect_stdout(sys.stderr):
                self.session = self.runtime.InferenceSession(model, options, providers=providers)
        except Exception as exc:  # ONNX Runtime errors derive directly from Exception.
            raise RuntimeError(f"ONNX Runtime could not load {self.title}: {exc}") from exc
        self.session.disable_fallback()
        if self.session.get_providers()[0] != providers[0]:
            raise RuntimeError("CUDA could not start")

    def _fallback(self, reason: str) -> None:
        logging.warning("%s, continuing on CPU FP32", reason)
        self.device = "cpu"
        self.session = None  # Release GPU memory first.
        self._open()

    def _infer(self, pixels: np.ndarray) -> list[np.ndarray]:
        """All outputs for one image, moving to the CPU when CUDA runs out of memory."""
        try:
            return self._forward(pixels)
        except RuntimeError as exc:
            if self.device != "cuda" or not re.search("allocate|out of memory", str(exc), re.I):
                raise
            self._fallback("CUDA out of memory")
            return self._forward(pixels)

    def _forward(self, pixels: np.ndarray) -> list[np.ndarray]:
        try:
            return [output[0] for output in self.session.run(None, {self.feed: pixels})]
        except Exception as exc:
            raise RuntimeError(f"ONNX Runtime failed: {exc}") from exc

    def memory(self) -> dict[str, float]:
        return {}


class YOLOX(OnnxDetector):
    """The input follows the image shape unless size is given."""

    title, feed = "YOLOX", "images"

    def __init__(self, cfg: Settings, name: str, size: tuple[int, int] | None = None) -> None:
        if name not in SHA256:
            raise ValueError(f"Unknown YOLOX model {name}")
        self.name, self.size = name, size
        super().__init__(cfg)

    def _model(self) -> bytes:
        return prepare(released(self.name), self.name)

    def predict(self, image: Image) -> list[Detection]:
        size = self.size or fit_input(image.shape[:2])
        output = self._infer(preprocess(image, size))[0]
        rows = postprocess(output, size, image.shape[:2], self.confidence)
        return [Detection(box, NAMES[label], score) for box, label, score in rows]
