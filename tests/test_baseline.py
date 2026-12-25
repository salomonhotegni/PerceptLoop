import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from perceptloop.cli import main
from perceptloop.core import PROFILES, Frame, settings
from perceptloop.inference import MockDetector, SSDLite, select_device
from perceptloop.pipeline import draw, run
from perceptloop.streaming import Stream


@pytest.fixture
def video(tmp_path: Path) -> str:
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 96))
    assert writer.isOpened()
    for i in range(10):
        writer.write(np.full((96, 160, 3), i * 10, np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize("name", PROFILES)
def test_profile(name):
    assert settings(name).size == 320


@pytest.mark.parametrize(
    "option",
    [
        {"buffer": 0},
        {"confidence": float("nan")},
        {"size": 321},
        {"width": True},
        {"device": "gpu"},
        {"size": 672},
        {"precision": "bf16"},
    ],
)
def test_bad_options(option):
    with pytest.raises(ValueError):
        settings("cpu", **option)


def test_overrides(tmp_path):
    p = tmp_path / "local.yaml"
    p.write_text("width: 960\nsize: 384")
    cfg = settings("cpu", p, size=640)
    assert (cfg.width, cfg.size) == (960, 640)
    p.write_text("unknown: yes")
    with pytest.raises(ValueError):
        settings("cpu", p)


@pytest.mark.parametrize(
    ("request_device", "available", "expected"),
    [("cpu", True, "cpu"), ("cuda", False, "cpu"), ("auto", False, "cpu"), ("auto", True, "cuda")],
)
def test_device(request_device, available, expected):
    assert select_device(request_device, available) == expected


def test_mock_overlay():
    image = np.zeros((200, 200, 3), np.uint8)
    det = MockDetector().predict(image)
    assert det[0].box == (50, 50, 150, 150)
    draw(image, det, "test")
    assert image.any()


def test_evict_oldest(video):
    stream = Stream(video, settings("cpu", buffer=1))
    try:
        for i in range(3):
            stream._publish(Frame(i, 0, np.zeros((2, 2, 3), np.uint8)))
        assert stream.queue.qsize() == 1 and stream.dropped == 2
        assert stream.next_frame().index == 2
    finally:
        stream.cap.release()


def test_offline(video):
    r = run(video, settings("cpu", buffer=1), MockDetector(), offline=True, headless=True)
    assert r["captured"] == r["inferred"] == r["detections"] == 10
    assert r["rendered"] == r["dropped"] == 0
    assert r["inference_ms"]["p50"] <= r["end_to_end_ms"]["p50"]


@pytest.mark.parametrize("suffix", [".webm", ".avi"])
def test_record_writes_annotated_frames(video, tmp_path, suffix):
    out = tmp_path / f"out{suffix}"
    cfg = settings("cpu", buffer=1, tracking=True)
    trace = tmp_path / "trace.jsonl"
    r = run(video, cfg, MockDetector(), offline=True, headless=True, record=out, trace=trace)
    assert r["recorded"] == r["processed"] == 10 and r["rendered"] == 0
    assert len(trace.read_text().splitlines()) == 10
    cap = cv2.VideoCapture(str(out))
    try:
        frames = []
        while (ok := cap.read())[0]:
            frames.append(ok[1])
    finally:
        cap.release()
    assert len(frames) == 10 and frames[0].shape == (96, 160, 3)
    # The plain clip is grey; the recording carries the boxes and status overlay.
    assert np.ptp(frames[0].astype(int).sum(axis=2)) > 100


@pytest.mark.parametrize("name", ["out.mkv", "exists.webm"])
def test_record_rejects_bad_target(video, tmp_path, name):
    out = tmp_path / name
    if name.startswith("exists"):
        out.write_bytes(b"keep")
    with pytest.raises(ValueError):
        run(video, settings("cpu"), MockDetector(), offline=True, headless=True, record=out)
    assert not name.startswith("exists") or out.read_bytes() == b"keep"


def test_record_cli(video, tmp_path, monkeypatch, capsys):
    out = tmp_path / "demo.webm"
    argv = ["perceptloop", "run", "--source", video, "--backend", "mock", "--headless"]
    monkeypatch.setattr(sys, "argv", argv + ["--record", str(out), "--limit", "4"])
    assert main() == 0
    r = json.loads(capsys.readouterr().out)
    assert r["recorded"] == 4 and out.stat().st_size > 0


def test_paced_cli(video, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "perceptloop",
            "run",
            "--source",
            video,
            "--backend",
            "mock",
            "--headless",
            "--limit",
            "3",
        ],
    )
    assert main() == 0
    r = json.loads(capsys.readouterr().out)
    assert r["inferred"] == 3 and r["mode"] == "paced"


def test_preview_preserves_frame_zero_through_cli(video, monkeypatch, capsys):
    seen = []

    class Observed(MockDetector):
        def __init__(self, cfg, *, cuda_byte_upload=False):
            assert cuda_byte_upload

        def predict(self, image):
            seen.append((image.shape, int(image[0, 0, 0])))
            image.fill(255)
            return super().predict(image)

    monkeypatch.setattr("perceptloop.cli.SSDLite", Observed)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "perceptloop",
            "benchmark",
            "--source",
            video,
            "--warmup",
            "1",
            "--warmup-preview",
            "--cuda-byte-upload",
        ],
    )
    assert main() == 0
    r = json.loads(capsys.readouterr().out)
    assert r["warmup_preview"] and r["cuda_byte_upload"] and r["warmup"] == 1
    assert r["captured"] == r["processed"] == r["inferred"] == 10
    assert r["dropped"] == r["pending"] == 0
    assert seen == [((96, 160, 3), 0)] + [((96, 160, 3), i * 10) for i in range(10)]


def test_preview_rejects_live_capture():
    with pytest.raises(ValueError, match="local video file"):
        run("webcam", settings("cpu"), MockDetector(), warmup=1, warmup_preview=True)


def test_rotated_file_is_read_upright(tmp_path):
    path = tmp_path / "phone.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 96))
    image = np.zeros((96, 160, 3), np.uint8)
    image[:, :80] = 255
    for _ in range(3):
        writer.write(image)
    writer.release()
    data = bytearray(path.read_bytes())
    matrix = data.index(b"tkhd") + 44
    turn = (0, 1 << 16, 0, -(1 << 16), 0, 0, 0, 0, 1 << 30)  # a quarter turn clockwise
    data[matrix : matrix + 36] = struct.pack(">9i", *turn)
    path.write_bytes(data)
    stream = Stream(str(path), settings("cpu"), offline=True)
    try:
        frame = stream.preview()
    finally:
        stream.close()
    assert frame.shape == (160, 96, 3)
    assert frame[:70].mean() > 200 and frame[90:].mean() < 50


def test_invalid_capture(tmp_path):
    p = tmp_path / "empty.avi"
    p.touch()
    with pytest.raises((ValueError, RuntimeError)):
        run(str(p), settings("cpu"), MockDetector(), headless=True)


def test_failed_read(monkeypatch, video):
    cap = cv2.VideoCapture(video)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: cap)
    with pytest.raises(RuntimeError, match="Capture failed"):
        run("webcam", settings("cpu"), MockDetector(), headless=True)
    assert not cap.isOpened()


def test_cuda_memory():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    probe = SSDLite.__new__(SSDLite)
    probe.device = "cuda"
    probe.torch = torch
    tensor = torch.zeros(1024, device="cuda")
    m = probe.memory()
    assert m["peak_reserved_mib"] >= m["reserved_mib"] >= m["allocated_mib"] > 0
    assert tensor.is_cuda


def test_oom_retries_once_on_cpu(monkeypatch):
    class FakeOOM(RuntimeError):
        pass

    detector = SSDLite.__new__(SSDLite)
    detector.device, detector.precision = "cuda", "fp16"
    events = []
    detector.torch = SimpleNamespace(
        cuda=SimpleNamespace(OutOfMemoryError=FakeOOM, empty_cache=lambda: events.append("clear"))
    )
    detector.model = SimpleNamespace(cpu=lambda: events.append("move"))

    def forward(image):
        events.append(detector.device)
        if detector.device == "cuda":
            raise FakeOOM
        return []

    monkeypatch.setattr(detector, "_forward", forward)
    assert detector.predict(np.zeros((10, 10, 3), np.uint8)) == []
    assert events == ["cuda", "move", "clear", "cpu"]
    assert detector.precision == "fp32"


@pytest.mark.parametrize("preview", [False, True])
def test_release_on_detector_failure(video, monkeypatch, preview):
    cap = cv2.VideoCapture(video)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: cap)

    class Broken(MockDetector):
        def predict(self, image):
            raise RuntimeError("model failed")

    with pytest.raises(RuntimeError, match="model failed"):
        run(
            video,
            settings("cpu", buffer=1),
            Broken(),
            headless=True,
            offline=True,
            warmup=int(preview),
            warmup_preview=preview,
        )
    assert not cap.isOpened()
