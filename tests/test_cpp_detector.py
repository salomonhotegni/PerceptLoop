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
    files = ("src/ssd.cpp", "src/yolox.cpp", "src/tiles.cpp", "tests/ssd_check.cpp")
    sources = [str(ROOT / "cpp" / f) for f in files]
    subprocess.run([*build, f"-I{ROOT / 'cpp/include'}", *sources, "-o", str(out)], check=True)
    return out


@pytest.fixture
def reference(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import ssd_reference

    return ssd_reference


@pytest.fixture
def yolox(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import yolox_reference

    return yolox_reference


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


@pytest.mark.parametrize("tiles", ["1", "4", "4,7@0.3-0.9", "3@0-0.5,3@0.5-1"])
@pytest.mark.parametrize("shape", [(375, 1242), (370, 1224), (480, 854), (1080, 1920)])
def test_tile_boxes_match_reference(binary, reference, shape, tiles):
    h, w = shape
    text = run(binary, b"", "tiles", w, h, tiles).decode()
    found = [tuple(map(int, line.split())) for line in text.splitlines()]
    assert found == reference.tile_boxes(shape, reference.parse_tiles(tiles))
    assert found[0] == (0, 0, w, h)
    # Every row reaches both sides of the frame, and neighbors overlap.
    start = 1
    for columns, *_ in reference.parse_tiles(tiles):
        row = found[start : start + columns]
        start += columns
        assert row[0][0] == 0 and row[-1][2] == w
        assert all(a[2] > b[0] for a, b in zip(row, row[1:], strict=False))


@pytest.mark.parametrize(
    "tiles", ["", "0", "2.5", "4,", "x", "4@0.5", "4@0.9-0.3", "4@0-1.5", "99"]
)
def test_invalid_tiles_are_rejected(binary, tiles):
    command = [str(binary), "tiles", "640", "480", tiles]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 4 and "Invalid tiles" in result.stderr


def merge(binary, shape, tiles, found):
    lines = [
        f"{i} {' '.join(map(str, box))} {score!r} {label}"
        for i, rows in enumerate(found)
        for box, label, score in rows
    ]
    text = run(binary, "\n".join(lines).encode(), "merge", shape[1], shape[0], tiles).decode()
    result = []
    for line in text.splitlines():
        *box, score, label = line.split()
        result.append((tuple(map(int, box)), label, float(score)))
    return result


def test_merge_matches_reference(binary, reference):
    shape, tiles, counts = (375, 1242), "4,7@0.3-0.9", []
    boxes = reference.tile_boxes(shape, reference.parse_tiles(tiles))
    for seed in range(20):
        rng = np.random.default_rng(seed)
        # The same objects seen in every tile, clipped to it, with some noise.
        centers = rng.uniform((0, 100), (1242, 330), (15, 2))
        sizes = rng.uniform(15, 160, (15, 2))
        found = []
        for left, top, right, bottom in boxes:
            rows = []
            for k, (center, size) in enumerate(zip(centers, sizes, strict=True)):
                noisy = np.concatenate([center - size / 2, center + size / 2]) + rng.normal(0, 4, 4)
                low = np.clip(noisy[:2], (left, top), (right, bottom)) - (left, top)
                high = np.clip(noisy[2:], (left, top), (right, bottom)) - (left, top)
                if (high - low > 3).all():
                    box = tuple(int(v) for v in np.rint(np.concatenate([low, high])))
                    rows.append((box, "car" if k % 2 else "person", float(rng.uniform(0.2, 1))))
            found.append(rows)
        want = reference.merge_tiles(found, boxes, shape)
        assert merge(binary, shape, tiles, found) == want
        counts.append((sum(map(len, found)), len(want)))
    assert all(0 < kept < total for total, kept in counts)


def test_merge_rules(binary):
    # Two half-width tiles over a 700 x 100 frame: 0 to 400 and 300 to 700.
    def result(*found):
        return merge(binary, (100, 700), "2", found)

    full, cut = ((280, 20, 420, 60), "car", 0.6), ((280, 20, 399, 60), "car", 0.9)
    # The left tile sees only part of the car, with a better score. The full view wins.
    assert result([full], [cut], []) == [full]
    # A box that ends at the edge of the frame is not cut off.
    edge = ((0, 20, 90, 100), "car", 0.5)
    assert result([], [edge], []) == [edge]
    # Coordinates move to the frame, and other classes do not suppress each other.
    person = ((100, 10, 150, 60), "person", 0.7)
    assert result([((400, 10, 450, 60), "car", 0.8)], [], [person]) == [
        ((400, 10, 450, 60), "car", 0.8),
        ((400, 10, 450, 60), "person", 0.7),
    ]
    # A part inside a whole object is dropped even though their IoU is low.
    whole, part = ((100, 10, 200, 90), "car", 0.9), ((110, 20, 150, 60), "car", 0.8)
    assert result([whole], [part], []) == [whole]


@pytest.mark.parametrize("shape", [(375, 1242), (640, 640), (480, 854), (90, 60), (1, 1)])
@pytest.mark.parametrize("size", [(384, 1248), (640, 640), (224, 640)])
def test_yolox_preprocess_matches_reference(binary, yolox, shape, size):
    image = np.random.default_rng(1).integers(0, 256, (*shape, 3), dtype=np.uint8)
    args = (shape[1], shape[0], size[1], size[0])
    out = np.frombuffer(run(binary, image.tobytes(), "yolox-preprocess", *args), np.float32)
    want = yolox.preprocess(image, size)
    # float32 sampling positions near 1242 are exact to about 0.0001 px, times up to 255 per px.
    assert np.abs(out.reshape(want.shape) - want).max() < 0.05


@pytest.mark.parametrize("threshold", [0.4, 0.05])
@pytest.mark.parametrize("size, shape", [((384, 1248), (375, 1242)), ((224, 640), (480, 854))])
def test_yolox_postprocess_matches_reference(binary, yolox, size, shape, threshold):
    count = sum(size[0] // s * (size[1] // s) for s in (8, 16, 32))
    for seed in range(5):
        rng = np.random.default_rng(seed)
        output = rng.uniform(0, 1, (count, 8)).astype(np.float32)
        output[:, 2:4] = rng.normal(1, 0.7, (count, 2))
        output[:, 4] *= rng.uniform(0, 1, count) < 0.1
        args = (3, size[1], size[0], shape[1], shape[0], threshold)
        text = run(binary, output.tobytes(), "yolox-postprocess", *args).decode()
        found = []
        for line in text.splitlines():
            *box, label, score = line.split()
            found.append((tuple(map(int, box)), int(label), np.float32(score)))
        want = yolox.postprocess(output, size, shape, threshold)
        assert found and found == [(b, c, np.float32(s)) for b, c, s in want]


def test_yolox_rejects_other_sizes(binary):
    command = [str(binary), "yolox-postprocess", "3", "1242", "375", "1242", "375", "0.4"]
    assert subprocess.run(command, input=b"", capture_output=True, check=False).returncode != 0
