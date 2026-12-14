from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from perceptloop.core import Detection
from perceptloop.embeddings import crop, normalize


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import embedding_study

    return embedding_study


def test_crop_exclusions_and_coordinates():
    image = np.full((20, 30, 3), (10, 20, 30), np.uint8)
    for label in ("person", " FACE ", "pedestrian"):
        assert crop(image, (0, 0, 20, 20), label) is None
    assert crop(image, (0, 0, 4, 20), "cup") is None
    out = crop(image, (-4, 1, 16, 15), "cup")
    assert out.shape == (14, 16, 3)
    assert out[0, 0].tolist() == [30, 20, 10]


def test_normalized_cpu_vector():
    assert normalize(np.zeros(4)) is None
    assert normalize(np.array([1, np.nan])) is None
    out = normalize(np.array([3, 4]))
    assert out.dtype == np.dtype("<f4")
    assert out.tolist() == pytest.approx([0.6, 0.8])


def test_transforms(study):
    image = np.full((80, 100, 3), 200, np.uint8)
    box = (10, 10, 90, 70)
    dark, same = study.alter(image, box, "dark")
    assert same == box and dark[0, 0, 0] == 110
    scaled, small = study.alter(image, box, "scale")
    assert scaled.shape == image.shape and small[2] - small[0] == 44
    assert study.alter(image, box, "perspective")[1] == box
    with pytest.raises(ValueError):
        study.alter(image, box, "other")


def test_calibration_ties_and_missing_pairs(study):
    rows = [
        dict(positive=True, score=0.83),
        dict(positive=True, score=0.6),
        dict(positive=False, score=0.75),
        dict(positive=True, score=None),
    ]
    assert study.calibrate(rows) == 0.83
    m = study.metrics(rows, 0.83)
    assert m["correct"] == 1 and m["false_merges"] == 0 and m["below_threshold"] == 1
    assert m["positives"] == 3 and m["covered_positive"] == 2 and m["auc"] == 0.5
    with pytest.raises(ValueError):
        study.calibrate(rows[:2])


@pytest.mark.parametrize(("hits", "status"), [(0, "missed"), (1, "unconfirmed"), (2, "confirmed")])
def test_detector_failure_stages(study, monkeypatch, hits, status):
    monkeypatch.setattr(study, "image_at", lambda s, i: None)
    box = (0, 0, 12, 12)
    seq = SimpleNamespace(label="cup", paths=[None] * 24, truth=[{1: box}] * 24, fps=24)
    calls = iter([[Detection(box, "cup", 0.95)] if j < hits else [] for j in range(6)])
    detector = SimpleNamespace(predict=lambda image: next(calls))
    truth, observed, reason = study.select(seq, 1, 1, detector)
    assert truth == (18, box) and reason == status
    assert observed == ((19, box) if hits == 2 else None)
