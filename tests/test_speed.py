"""Settings that keep a run fast must not change what other programs find in the database."""

import shutil
import sqlite3
from contextlib import closing

import cv2
import numpy as np
import pytest

from perceptloop.core import Detection, settings
from perceptloop.episodes import Episodes
from perceptloop.pipeline import run


def add(store, label="cup"):
    row = (label, 0, 0, 9e9, store.session, 0, "[0,0,9,9]", 0.9, None, 1, "observed")
    with store.db:
        store.db.execute(f"INSERT INTO objects VALUES(NULL{',?' * len(row)})", row)


def labels(path):
    with closing(Episodes(path, readonly=True)) as store:
        return [row["label"] for row in store.db.execute("SELECT label FROM objects ORDER BY id")]


def files(folder):
    return sorted(p.name for p in folder.iterdir())


def test_a_run_leaves_one_plain_file(tmp_path):
    path = tmp_path / "scene.sqlite"
    with closing(Episodes(path, create=True)) as store:
        store.stream()
        assert store.streaming
        add(store)
        assert labels(path) == ["cup"]  # Another program sees it during the run.
    assert files(tmp_path) == ["scene.sqlite"]
    assert labels(path) == ["cup"]
    assert files(tmp_path) == ["scene.sqlite"]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_a_crash_loses_nothing_that_was_committed(tmp_path):
    path, crash = tmp_path / "scene.sqlite", tmp_path / "crash"
    crash.mkdir()
    with closing(Episodes(path, create=True)) as store:
        store.stream()
        add(store)
        for name in ("scene.sqlite", "scene.sqlite-wal"):  # As a killed program leaves them.
            shutil.copy(tmp_path / name, crash / name)
    assert labels(crash / "scene.sqlite") == ["cup"]
    with closing(Episodes(crash / "scene.sqlite")) as store:
        store.stream()
        add(store, "clock")
    assert files(crash) == ["scene.sqlite"]
    assert labels(crash / "scene.sqlite") == ["cup", "clock"]


def test_a_reader_does_not_break_the_end_of_a_run(tmp_path):
    path = tmp_path / "scene.sqlite"
    store = Episodes(path, create=True)
    store.stream()
    add(store)
    with closing(Episodes(path, readonly=True)) as reader:
        cursor = reader.db.execute("SELECT label FROM objects")
        assert cursor.fetchone()[0] == "cup"
        store.close()
    assert labels(path) == ["cup"]


def test_forgotten_objects_leave_the_file(tmp_path):
    path = tmp_path / "scene.sqlite"
    with closing(Episodes(path, create=True)) as store:
        store.stream()
        add(store, "secret-label")
        assert store.forget(1)
    assert b"secret-label" not in path.read_bytes()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_opencv_leaves_the_cores_to_a_detector_on_the_cpu(tmp_path, device):
    class Probe:
        precision = "fp32"

        def __init__(self):
            self.device, self.threads = device, set()

        def predict(self, image):
            self.threads.add(cv2.getNumThreads())
            return [Detection((8, 8, 40, 40), "cup", 0.9)]

        def memory(self):
            return {}

    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(5):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    before = cv2.getNumThreads()
    try:
        cv2.setNumThreads(3)
        probe, db = Probe(), tmp_path / "scene.sqlite"
        run(str(path), settings("cpu", tracking=True), probe, offline=True, headless=True, db=db)
        assert probe.threads == {1 if device == "cpu" else 3}
        assert cv2.getNumThreads() == 3
    finally:
        cv2.setNumThreads(before)
    assert not list(tmp_path.glob("*.sqlite-*"))
