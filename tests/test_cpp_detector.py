import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def binary(tmp_path_factory):
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if not compiler:
        pytest.skip("No C++ compiler")
    out = tmp_path_factory.mktemp("cpp") / "ssd-check"
    build = [compiler, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off"]
    sources = [str(ROOT / "cpp/src/ssd.cpp"), str(ROOT / "cpp/tests/ssd_check.cpp")]
    subprocess.run([*build, f"-I{ROOT / 'cpp/include'}", *sources, "-o", str(out)], check=True)
    return out


@pytest.fixture
def reference(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import ssd_reference

    return ssd_reference


def run(binary, data, *args):
    command = [str(binary), *map(str, args)]
    return subprocess.run(command, input=data, capture_output=True, check=True).stdout


@pytest.mark.parametrize("shape", [(375, 1242), (320, 320), (480, 854), (7, 5), (1, 1), (640, 640)])
def test_preprocess_matches_reference(binary, reference, shape):
    image = np.random.default_rng(1).integers(0, 256, (*shape, 3), dtype=np.uint8)
    h, w = shape
    out = np.frombuffer(run(binary, image.tobytes(), "preprocess", w, h, w * 3), np.float32)
    want = reference.preprocess(image)
    assert np.abs(out.reshape(want.shape) - want).max() < 2e-4
    # Rows can have padding, as in a cropped cv::Mat.
    padded = np.full((h, w * 3 + 5), 255, np.uint8)
    padded[:, : w * 3] = image.reshape(h, -1)
    same = np.frombuffer(run(binary, padded.tobytes(), "preprocess", w, h, w * 3 + 5), np.float32)
    assert np.array_equal(out, same)


def outputs(rng, anchors, classes):
    """Clustered boxes, so suppression matters, some of them outside the image."""
    centers = rng.uniform(-10, 330, (12, 2))[rng.integers(0, 12, anchors)]
    centers += rng.normal(0, 6, (anchors, 2))
    size = rng.uniform(30, 90, (anchors, 2))
    boxes = np.hstack([centers - size / 2, centers + size / 2]).astype(np.float32)
    scores = rng.dirichlet(np.full(classes, 0.3), anchors).astype(np.float32)
    return scores, boxes


@pytest.mark.parametrize("anchors, threshold", [(200, 0.4), (200, 0.05), (2500, 0.05), (0, 0.4)])
def test_postprocess_matches_reference(binary, reference, anchors, threshold):
    counts = []
    for seed in range(5):
        scores, boxes = outputs(np.random.default_rng(seed), anchors, 5)
        data = scores.tobytes() + boxes.tobytes()
        text = run(binary, data, "postprocess", anchors, 5, 1242, 375, threshold).decode()
        found = []
        for line in text.splitlines():
            *box, label, score = line.split()
            found.append((tuple(map(int, box)), int(label), np.float32(score)))
        want = reference.postprocess(scores, boxes, (375, 1242), threshold)
        assert found == [(b, c, np.float32(s)) for b, c, s in want]
        counts.append(len(found))
    # The largest case also reaches the limit of 300 results.
    assert max(counts) == 300 if anchors == 2500 else bool(counts[0]) == bool(anchors)
