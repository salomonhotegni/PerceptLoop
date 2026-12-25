import hashlib
import json
import logging
import sys

import cv2
import numpy as np
import pytest

from perceptloop import rfdetr, yolox
from perceptloop.cli import main
from perceptloop.core import Detection, settings


def raw(*found):
    """Network outputs holding (query, center x, center y, width, height, column, score) boxes."""
    boxes, logits = np.zeros((300, 4), np.float32), np.full((300, 91), -20, np.float32)
    for query, x, y, width, height, column, score in found:
        boxes[query] = x, y, width, height
        logits[query, column] = np.log(score / (1 - score))
    return boxes, logits


class Session:
    """Stands in for ONNX Runtime with one cup in the middle of the frame."""

    def __init__(self, errors=()):
        self.errors, self.shapes = list(errors), []

    def run(self, _, inputs):
        self.shapes.append(inputs["input"].shape)
        if self.errors:
            raise self.errors.pop(0)
        return [output[None] for output in raw((7, 0.5, 0.5, 0.25, 0.5, 47, 0.9))]


def fake(session, device="cpu"):
    detector = rfdetr.RFDETR.__new__(rfdetr.RFDETR)
    detector.confidence, detector.device, detector.session = 0.4, device, session
    return detector


def test_columns_follow_the_original_coco_numbers():
    names = dict(zip(rfdetr.COLUMNS, yolox.NAMES, strict=True))
    assert [names[i] for i in (1, 13, 27, 47, 67, 70, 72, 84, 90)] == [
        "person",
        "stop sign",
        "backpack",
        "cup",
        "dining table",
        "toilet",
        "tv",
        "book",
        "toothbrush",
    ]
    detection = pytest.importorskip("torchvision.models.detection")
    listed = detection.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.meta["categories"]
    assert all(listed[i] == name for i, name in names.items())


def test_preprocess_stretches_and_normalizes_rgb():
    image = np.zeros((90, 160, 3), np.uint8)
    image[:] = (0, 128, 255)  # BGR
    pixels = rfdetr.preprocess(image)
    assert pixels.shape == (1, 3, 576, 576) and pixels.dtype == np.float32
    want = [(1 - 0.485) / 0.229, (128 / 255 - 0.456) / 0.224, -0.406 / 0.225]
    assert np.allclose(pixels[0].reshape(3, -1).T, want, atol=1e-5)


def test_predict_maps_boxes_to_the_frame():
    session = Session()
    found = fake(session).predict(np.zeros((720, 1280, 3), np.uint8))
    assert found == [Detection((480, 180, 800, 540), "cup", pytest.approx(0.9))]
    assert session.shapes == [(1, 3, 576, 576)]


def test_postprocess_threshold_order_and_limits():
    rows = rfdetr.postprocess(
        *raw(
            (0, 0.0, 0.0, 0.5, 0.5, 1, 0.5),  # Reaches outside the image.
            (1, 0.5, 0.5, 0.2, 0.2, 47, 0.8),
            (1, 0.5, 0.5, 0.2, 0.2, 46, 0.6),  # A second class for the same box.
            (2, 0.5, 0.5, 0.2, 0.2, 47, 0.3),
            (3, 0.5, 0.5, 0.2, 0.2, 12, 0.9),  # A column without a class.
        ),
        (100, 200),
        0.4,
    )
    assert [(box, yolox.NAMES[label]) for box, label, _ in rows] == [
        ((80, 40, 120, 60), "cup"),
        ((80, 40, 120, 60), "wine glass"),
        ((0, 0, 50, 25), "person"),
    ]
    assert [score for *_, score in rows] == pytest.approx([0.8, 0.6, 0.5])
    assert rfdetr.postprocess(*raw(), (100, 200), 0.4) == []


def test_out_of_memory_moves_to_cpu(monkeypatch, caplog):
    detector = fake(Session([Exception("Failed to allocate memory for buffer")]), "cuda")
    monkeypatch.setattr(detector, "_open", lambda: setattr(detector, "session", Session()))
    assert len(detector.predict(np.zeros((72, 128, 3), np.uint8))) == 1
    assert detector.device == "cpu" and "out of memory" in caplog.text


def test_file_is_checked(monkeypatch, tmp_path):
    monkeypatch.setenv("PERCEPTLOOP_CACHE", str(tmp_path))
    path = tmp_path / "rfdetr/rfdetr_medium.onnx"
    path.parent.mkdir()
    path.write_bytes(b"weights")
    detector = fake(None)
    with pytest.raises(ValueError, match="Delete it"):
        detector._model()
    monkeypatch.setattr(rfdetr, "SHA256", hashlib.sha256(b"weights").hexdigest())
    assert detector._model() == b"weights"


def test_missing_package_and_unsupported_settings(monkeypatch):
    with pytest.raises(ValueError, match="RF-DETR has no appearance"):
        rfdetr.RFDETR(settings("cpu", appearance="adaptive"))
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ImportError, match="RF-DETR needs ONNX Runtime"):
        rfdetr.RFDETR(settings("cpu"))


@pytest.fixture
def argv(tmp_path):
    path = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180))
    for _ in range(6):
        writer.write(np.zeros((180, 320, 3), np.uint8))
    writer.release()
    return ["perceptloop", "benchmark", "--source", str(path), "--backend", "rfdetr-m"]


def test_cli_runs_with_memory(argv, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("perceptloop.cli.RFDETR", lambda cfg: fake(Session()))
    extra = ["--keep-confidence", "0.1", "--db", str(tmp_path / "m.sqlite"), "--narrate"]
    monkeypatch.setattr(sys, "argv", argv + extra)
    assert main() == 0
    out = capsys.readouterr()
    result = json.loads(out.out)
    assert (result["backend"], result["input"]) == ("rfdetr-m", "576x576")
    assert result["processed"] == 6 and "cup #1 appeared" in out.err


@pytest.mark.parametrize(
    "extra,message",
    [
        (["--size", "640"], "--size applies to SSDLite"),
        (["--input", "640x640"], "YOLOX backend"),
        (["--cuda-byte-upload"], "SSDLite"),
        (["--appearance", "hybrid"], "appearance"),
    ],
)
def test_cli_rejects_options_of_other_backends(argv, monkeypatch, caplog, extra, message):
    monkeypatch.setattr(sys, "argv", argv + extra)
    with caplog.at_level(logging.ERROR):
        assert main() == 1
    assert message in caplog.text
