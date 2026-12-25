import hashlib
import json
import logging
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from perceptloop import yolox
from perceptloop.cli import main
from perceptloop.core import Detection, settings
from perceptloop.inference import MockDetector


def raw(size, *found):
    """Network output holding (stride, column, row, width, height, class, score) boxes."""
    grid, stride = yolox.anchors(size)
    out = np.zeros((len(grid), 85), np.float32)
    for s, column, row, width, height, label, score in found:
        i = np.flatnonzero((stride[:, 0] == s) & (grid == (column, row)).all(axis=1))[0]
        out[i, :5] = 0, 0, np.log(width / s), np.log(height / s), 1
        out[i, 5 + label] = score
    return out


class Session:
    """Stands in for ONNX Runtime with one car centered in a 1280x720 frame."""

    def __init__(self, errors=()):
        self.errors, self.shapes = list(errors), []

    def run(self, _, inputs):
        self.shapes.append(inputs["images"].shape)
        if self.errors:
            raise self.errors.pop(0)
        return [raw(self.shapes[-1][2:], (32, 10, 5, 100, 50, 2, 0.9))[None]]


def fake(session, device="cpu", size=None):
    detector = yolox.YOLOX.__new__(yolox.YOLOX)
    detector.name, detector.size, detector.confidence = "s", size, 0.4
    detector.device, detector.session = device, session
    return detector


@pytest.mark.parametrize(
    "shape,size",
    [
        ((720, 1280), (384, 640)),
        ((480, 640), (480, 640)),
        ((1280, 720), (640, 384)),
        ((720, 720), (640, 640)),
        ((375, 1242), (224, 640)),
        ((1, 5000), (32, 640)),
    ],
)
def test_input_holds_the_scaled_image(shape, size):
    assert yolox.fit_input(shape) == size
    assert yolox.preprocess(np.zeros((*shape, 3), np.uint8), size).shape == (1, 3, *size)


def test_input_size():
    assert yolox.parse_input("1248x384") == (384, 1248)
    for text in ("640", "640x", "0x32", "641x640", "640x-32", "9600x640", "640x384 "):
        with pytest.raises(ValueError, match="multiples of 32"):
            yolox.parse_input(text)


def test_names_are_the_coco_classes():
    assert len(set(yolox.NAMES)) == 80 and all(n == n.strip() for n in yolox.NAMES)
    assert [yolox.NAMES[i] for i in (0, 2, 11, 39, 41, 79)] == [
        "person",
        "car",
        "stop sign",
        "bottle",
        "cup",
        "toothbrush",
    ]
    detection = pytest.importorskip("torchvision.models.detection")
    names = detection.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.meta["categories"]
    assert yolox.NAMES == tuple(n for n in names if n not in ("__background__", "N/A"))


def test_predict_maps_boxes_to_the_frame():
    session = Session()
    image = np.zeros((720, 1280, 3), np.uint8)
    found = fake(session).predict(image)
    assert found == [Detection((540, 270, 740, 370), "car", pytest.approx(0.9))]
    # A square crop gets a square input, unless the size is fixed.
    fake(session).predict(image[:, :720])
    fake(session, size=(384, 1248)).predict(image)
    assert session.shapes == [(1, 3, 384, 640), (1, 3, 640, 640), (1, 3, 384, 1248)]


def test_postprocess_threshold_overlap_and_empty():
    size = (384, 640)
    boxes = [(32, 5, 5, 100, 100, 2, 0.9), (16, 10, 10, 100, 100, 2, 0.8)]
    other = (16, 10, 10, 100, 100, 7, 0.7)
    rows = yolox.postprocess(raw(size, *boxes), size, size, 0.4)
    assert [(label, round(score, 3)) for _, label, score in rows] == [(2, 0.9)]
    rows = yolox.postprocess(raw(size, boxes[0], other), size, size, 0.4)
    assert [label for _, label, _ in rows] == [2, 7]  # Classes do not suppress each other.
    assert yolox.postprocess(raw(size, *boxes), size, size, 0.95) == []


def test_out_of_memory_moves_to_cpu(monkeypatch, caplog):
    detector = fake(Session([Exception("Failed to allocate memory for buffer")]), "cuda")
    monkeypatch.setattr(detector, "_open", lambda: setattr(detector, "session", Session()))
    assert len(detector.predict(np.zeros((720, 1280, 3), np.uint8))) == 1
    assert detector.device == "cpu" and "out of memory" in caplog.text
    # Other failures, and any failure on the CPU, are errors.
    for device, text in (("cuda", "bad node"), ("cpu", "Failed to allocate memory")):
        with pytest.raises(RuntimeError, match=text):
            fake(Session([Exception(text)]), device).predict(np.zeros((32, 32, 3), np.uint8))


@pytest.fixture
def release(monkeypatch, tmp_path):
    """A small released file served without a network."""
    data = b"weights"
    served = SimpleNamespace(data=data, calls=0, path=tmp_path / "yolox/yolox_s.onnx")

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            return served.data

    def urlopen(url, timeout):
        assert url.endswith("/0.1.1rc0/yolox_s.onnx") and timeout
        served.calls += 1
        return Response()

    monkeypatch.setenv("PERCEPTLOOP_CACHE", str(tmp_path))
    monkeypatch.setattr(yolox, "urlopen", urlopen)
    monkeypatch.setitem(yolox.SHA256, "s", hashlib.sha256(data).hexdigest())
    return served


def test_download_is_checked_and_cached(release):
    release.data = b"weig"
    with pytest.raises(ValueError, match="incomplete or changed"):
        yolox.released("s")
    assert not release.path.exists()
    release.data = b"weights"
    assert yolox.released("s") == yolox.released("s") == b"weights"
    assert release.calls == 2 and [p.name for p in release.path.parent.iterdir()] == [
        "yolox_s.onnx"
    ]
    release.path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Delete it"):
        yolox.released("s")
    assert release.path.read_bytes() == b"damaged"


def test_missing_package_and_unsupported_settings(monkeypatch):
    with pytest.raises(ValueError, match="appearance"):
        yolox.YOLOX(settings("cpu", appearance="adaptive"), "s")
    with pytest.raises(ValueError, match="Unknown"):
        yolox.YOLOX(settings("cpu"), "x")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ImportError, match=r"perceptloop\[yolox\]"):
        yolox.YOLOX(settings("cpu"), "s")


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    for _ in range(6):
        writer.write(np.zeros((720, 1280, 3), np.uint8))
    writer.release()
    return str(path)


def test_cli_runs_memory_and_narration(video, tmp_path, monkeypatch, capsys):
    built = []

    def build(cfg, name, size):
        built.append((name, size))
        return fake(Session(), size=size)

    monkeypatch.setattr("perceptloop.cli.YOLOX", build)
    argv = ["perceptloop", "benchmark", "--source", video]  # YOLOX-S is the default.
    more = ["--input", "1248x384", "--db", str(tmp_path / "m.sqlite"), "--narrate"]
    for extra, used in (([], "auto"), (more, "1248x384")):
        monkeypatch.setattr(sys, "argv", argv + extra)
        assert main() == 0
        out = capsys.readouterr()
        result = json.loads(out.out)
        assert result["backend"] == "yolox-s" and result["input"] == used
        assert result["precision"] == "fp32" and result["processed"] == 6
    assert "car #1 appeared" in out.err
    assert built == [("s", None), ("s", (384, 1248))]


@pytest.mark.parametrize(
    "extra,message",
    [
        (["--backend", "yolox-s", "--size", "640"], "--input"),
        (["--backend", "yolox-s", "--input", "650x640"], "multiples of 32"),
        (["--backend", "yolox-s", "--cuda-byte-upload"], "SSDLite"),
        (["--backend", "yolox-s", "--appearance", "hybrid"], "appearance"),
        (["--backend", "mock", "--input", "640x640"], "YOLOX backend"),
    ],
)
def test_cli_rejects_options_of_other_backends(video, monkeypatch, caplog, extra, message):
    monkeypatch.setattr(sys, "argv", ["perceptloop", "benchmark", "--source", video, *extra])
    with caplog.at_level(logging.ERROR):
        assert main() == 1
    assert message in caplog.text


@pytest.mark.parametrize(
    "extra,reason",
    [
        (["--profile", "endurance", "--paced"], "adaptive appearance"),
        (["--appearance", "hybrid"], "hybrid appearance"),
        (["--size", "480"], "size"),
        (["--config", "size.yaml"], "size"),
        (["--cuda-byte-upload"], "--cuda-byte-upload"),
    ],
)
def test_options_that_need_ssdlite_select_it(
    video, tmp_path, monkeypatch, capsys, caplog, extra, reason
):
    (tmp_path / "size.yaml").write_text("size: 480\n")
    monkeypatch.chdir(tmp_path)
    detector = MockDetector()
    detector.hybrid = True
    monkeypatch.setattr("perceptloop.cli.SSDLite", lambda cfg, cuda_byte_upload: detector)
    monkeypatch.setattr(sys, "argv", ["perceptloop", "benchmark", "--source", video, *extra])
    with caplog.at_level(logging.INFO):
        assert main() == 0
    assert json.loads(capsys.readouterr().out)["backend"] == "ssdlite"
    assert reason in caplog.text


def test_threads_follow_the_allowed_cpus(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 8)
    for allowed, threads in ((range(2), 2), (range(8), 0)):
        monkeypatch.setattr("os.sched_getaffinity", lambda _, a=allowed: set(a), raising=False)
        assert yolox.cpu_limit() == threads
    monkeypatch.delattr("os.sched_getaffinity")
    assert yolox.cpu_limit() == 0


def graph(weight=1.0):
    """A tiny graph with the fixed input and the Reshape that the released files have."""
    onnx = pytest.importorskip("onnx")
    helper, kind = onnx.helper, onnx.TensorProto.FLOAT
    kernel = np.full((85, 3, 32, 32), weight / 3072, np.float32)
    nodes = [
        helper.make_node("Conv", ["images", "kernel"], ["a"], strides=[32, 32]),
        helper.make_node("Reshape", ["a", "shape"], ["b"]),
        helper.make_node("Transpose", ["b"], ["output"], perm=[0, 2, 1]),
    ]
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "g",
            [helper.make_tensor_value_info("images", kind, [1, 3, 64, 64])],
            [helper.make_tensor_value_info("output", kind, [1, 4, 85])],
            [
                onnx.numpy_helper.from_array(kernel, "kernel"),
                onnx.numpy_helper.from_array(np.array([1, 85, -1]), "shape"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 11)],
        ir_version=6,
    )
    return model.SerializeToString()


def test_prepared_graph_accepts_other_sizes():
    runtime = pytest.importorskip("onnxruntime")
    data = yolox.prepare(graph(), "s")
    session = runtime.InferenceSession(data, providers=["CPUExecutionProvider"])
    assert session.get_modelmeta().custom_metadata_map["labels"].splitlines() == list(yolox.NAMES)
    images = np.stack([np.full((3, 64, 128), v, np.float32) for v in (1, 5)])
    out = session.run(None, {"images": images})[0]
    assert out.shape == (2, 8, 85) and np.allclose(out[0], 1) and np.allclose(out[1], 5)


def test_loads_and_runs_on_cpu(release, monkeypatch):
    pytest.importorskip("onnxruntime")
    release.data = graph(0)
    monkeypatch.setitem(yolox.SHA256, "s", hashlib.sha256(release.data).hexdigest())
    # The tiny graph has one stride, so give it the matching anchors.
    monkeypatch.setattr(yolox, "STRIDES", (32,))
    yolox.anchors.cache_clear()
    try:
        detector = yolox.YOLOX(settings("cpu"), "s", (64, 128))
        assert detector.predict(np.zeros((90, 160, 3), np.uint8)) == []
        assert (detector.device, detector.precision, detector.memory()) == ("cpu", "fp32", {})
    finally:
        yolox.anchors.cache_clear()
