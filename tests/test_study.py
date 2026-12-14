import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from perceptloop.core import Detection, settings
from perceptloop.datasets import Sequence, davis, mot
from perceptloop.inference import MockDetector
from perceptloop.pipeline import run
from perceptloop.statistics import choose, paired_interval, summarize
from perceptloop.streaming import OfflineFrames
from perceptloop.tracking import Tracker


def test_fork_preserves_motion_and_isolates_corrections():
    tracker = Tracker()
    for i in range(3):
        tracker.update(i / 10, [Detection((i, 0, i + 10, 10), "cup", 1)])
    branch = tracker.fork()
    assert branch.update(0.3, None) == tracker.update(0.3, None)
    assert branch.uncertainty_at(0.4) == tracker.uncertainty_at(0.4)
    original = tracker.projected_boxes(0.5)
    branch.update(0.4, [Detection((7, 0, 17, 10), "cup", 1)])
    assert tracker.time == 0.3 and tracker.projected_boxes(0.5) == original
    assert branch.projected_boxes(0.5) != original


def test_paired_targets_do_not_advance_rollout(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from counterfactual import utility

    box = (0, 0, 10, 10)
    seq = Sequence("clip", "cup", 24, (tmp_path,) * 4, ({1: box},) * 4, "")
    tracker = Tracker()
    assert utility(tracker, seq, 0, [Detection(box, "cup", 1)]) == 1
    assert utility(tracker, seq, 0, None) == 0
    assert tracker.time is None and not tracker.states


def test_native_detector_shape_accounts_for_long_side_cap(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from detector_resolution import backbone_input

    assert backbone_input("fasterrcnn_native", 800, (480, 854)) == [1, 3, 768, 1344]
    assert backbone_input("fasterrcnn_native", 800, (854, 480)) == [1, 3, 1344, 768]
    assert backbone_input("fasterrcnn_native", 800, (480, 640)) == [1, 3, 800, 1088]
    assert backbone_input("ssdlite", 320, (480, 854)) == [1, 3, 320, 320]


def test_indexed_masks_and_pull_stream(tmp_path):
    a = tmp_path / "JPEGImages" / "480p" / "sample"
    b = tmp_path / "Annotations" / "480p" / "sample"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    for i in range(3):
        cv2.imwrite(str(a / f"{i:05d}.jpg"), np.zeros((20, 30, 3), np.uint8))
        mask = np.zeros((20, 30), np.uint8)
        mask[:2] = 255
        if i != 1:
            mask[5:10, 7:13] = 1
        indexed = Image.fromarray(mask)
        indexed.putpalette([0, 0, 0, 255, 255, 255] + [0] * 762)
        indexed.save(b / f"{i:05d}.png")
    seq = davis(tmp_path, "sample", "cup", fps=24)
    assert seq.truth == ({1: (7, 5, 13, 10)}, {}, {1: (7, 5, 13, 10)})
    trace = tmp_path / "frames.jsonl"
    r = run(
        OfflineFrames(seq.images(), seq.fps),
        settings("cpu", policy="resource"),
        MockDetector(),
        offline=True,
        headless=True,
        trace=trace,
    )
    assert r["processed"] == 3 and r["dropped"] == 0
    assert json.loads(trace.read_text().splitlines()[2])["source_s"] == pytest.approx(2 / 24)
    (b / "00001.png").rename(b / "00004.png")
    with pytest.raises(ValueError):
        davis(tmp_path, "sample", "cup", fps=24)


def test_mot_mapping(tmp_path):
    (tmp_path / "img1").mkdir()
    (tmp_path / "gt").mkdir()
    (tmp_path / "seqinfo.ini").write_text(
        "[Sequence]\nseqLength=2\nframeRate=15\nimExt=.jpg\nimDir=img1"
    )
    for i in (1, 2):
        cv2.imwrite(str(tmp_path / "img1" / f"{i:06d}.jpg"), np.zeros((20, 30, 3), np.uint8))
    gt = tmp_path / "gt" / "gt.txt"
    gt.write_text("1,7,3,5,6,7,1,3,1\n2,7,4,5,6,7,0,3,1\n2,9,1,1,2,2,1,2,1")
    seq = mot(tmp_path, "car", class_id=3)
    assert seq.truth == ({7: (2, 4, 8, 11)}, {}) and seq.fps == 15
    gt.write_text("3,7,3,5,6,7,1,3,1")
    with pytest.raises(ValueError):
        mot(tmp_path, "car", class_id=3)


def test_bootstrap_paired_by_name():
    r = paired_interval({"a": 3, "b": 10}, {"b": 9, "a": 2}, 7, 100)
    assert r == dict(n=2, delta=1, low=1, high=1)
    with pytest.raises(ValueError):
        paired_interval({"a": 3, "b": 10}, {"a": 3, "c": 10}, 7, 100)


def test_summary_and_selection():
    a = dict(
        HOTA=0.5,
        IDF1=0.3,
        call_fraction=0.5,
        p95_ms=2,
        cost_ms_per_s=10,
        rss_mib=5,
        vram_mib=0,
        calls=5,
        frames=10,
        IDSW=1,
    )
    policies = {
        "a": a,
        "b": a | dict(HOTA=0.45),
        "c": a | dict(HOTA=0.51, call_fraction=1.0, calls=10),
    }
    summary = summarize({"first": policies, "second": policies})
    assert summary["a"]["pareto"] and not summary["b"]["pareto"]
    assert summary["c"]["IDSW"] == 2
    assert choose(summary, 0.1) == "a" and choose(summary, 0) == "c"
    with pytest.raises(ValueError):
        summarize({"first": policies, "second": {"a": a}})


def test_export_has_no_post_action_fields(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from policy_data import example

    r = dict(
        frame=3,
        motion=0.1,
        local_fraction=0.42,
        uncertainty=0.5,
        cost_ms=30,
        gap_ms=100,
        full_gap_ms=200,
        spacing_ms=120,
        memory_signal=None,
        load=dict(gpu_pct=30, free_mib=100, queue_fraction=0),
        detect=True,
        inference_ms=20,
        reason="motion",
        tracks=[{}],
    )
    row = example(r, "clip")
    assert row["action"] == "detect"
    assert (
        not {"frame", "detect", "reason", "inference_ms", "tracks", "sequence"}
        & row["features"].keys()
    )


def test_split_guard(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study import validate

    with pytest.raises(ValueError):
        validate(dict(train={"a": 1}, val={"a": 1, "b": 1}), tmp_path)
