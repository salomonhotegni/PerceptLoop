import os
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from perceptloop.core import Detection
from perceptloop.flow import Motion

ROOT = Path(__file__).parents[1]
LABELS = ("car", "potted plant", "person")


@pytest.fixture(scope="session")
def binary(tmp_path_factory):
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if not compiler:
        pytest.skip("No C++ compiler")
    out = tmp_path_factory.mktemp("cpp") / "perceptloop-track"
    build = [compiler, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off"]
    sources = sorted(str(p) for p in (ROOT / "cpp/src").glob("track*.cpp"))
    subprocess.run([*build, f"-I{ROOT / 'cpp/include'}", *sources, "-o", str(out)], check=True)
    return out


@pytest.fixture
def parity(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import tracker_parity

    return tracker_parity


def scenario(rng, parity, *, motion, crowded=False, fast=False, look=False):
    """Moving, jittered boxes with misses, false alarms, skipped frames, regions and gaps."""
    n = 40 if crowded else 6
    objects = [
        [rng.uniform(0, 600), rng.uniform(0, 300), rng.uniform(-150, 150), rng.uniform(-60, 60)]
        + [rng.randint(15, 120), rng.randint(15, 120), rng.choice(LABELS)]
        for _ in range(n)
    ]
    colors = [[rng.random() for _ in range(5)] for _ in objects]
    gaps = [1 / 30, 1 / 30, 1 / 30, 0.1, 0.1, rng.uniform(0, 0.3), 1.2]
    if fast:  # Several misses fit inside the short recovery window.
        gaps = [1 / 60, 1 / 60, 1 / 30]
    t, steps = rng.uniform(0, 5), []
    for _ in range(80):
        dt = rng.choice([0.0, *gaps])
        t += dt
        found, looks = [], {}
        for o, color in zip(objects, colors, strict=True):
            o[0] += o[2] * dt
            o[1] += o[3] * dt
            if rng.random() < 0.25:
                continue
            x, y = (round(v + rng.gauss(0, 3)) for v in o[:2])
            box = (x, y, x + o[4] + rng.randint(-2, 2), y + o[5] + rng.randint(-2, 2))
            found.append(Detection(box, o[6], rng.random()))
            if look and rng.random() < 0.9:
                vector = np.array([v + rng.gauss(0, 0.2) for v in color], "<f4")
                looks[box] = vector / np.linalg.norm(vector)
        rng.shuffle(found)
        shifts = {i: (rng.gauss(0, 6), rng.gauss(0, 6)) for i in range(1, 30) if rng.random() < 0.4}
        camera = (rng.gauss(0, 8), rng.gauss(0, 8)) if rng.random() < 0.7 else None
        steps.append(
            parity.Step(
                t,
                None if rng.random() < 0.3 else found,
                (100, 50, 500, 300) if rng.random() < 0.15 else None,
                Motion(camera, shifts, 0) if motion and rng.random() < 0.7 else None,
                looks if look else None,
            )
        )
    return steps


@pytest.mark.parametrize(
    "name", ["default", "flow", "recover-overlap", "recover-last", "weak", "look"]
)
def test_matches_python_tracker(binary, parity, name):
    options = parity.VARIANTS[name]
    changed = 0
    for seed in range(25):
        rng = random.Random(f"{name}-{seed}")
        steps = scenario(
            rng,
            parity,
            motion=options.get("flow", False),
            crowded=seed % 5 == 0,
            fast=seed % 2 == 1,
            look=name == "look",
        )
        expected = parity.python_tracks(steps, options)
        diff = parity.replay(binary, steps, expected, options)
        assert diff.tracks > 100
        if name == "look":
            plain = [parity.Step(s.t, s.detections, s.region) for s in steps]
            changed += parity.python_tracks(plain, options)[-1] != expected[-1]
        assert not diff.mismatches, (seed, diff.mismatches[0])
        assert diff.max_float_error < 1e-6
        assert diff.rounding_ties <= 5
    assert changed >= 5 or name != "look"  # The looks must have changed some matches.


def test_track_limit(binary, parity):
    many = [Detection((i * 20, 0, i * 20 + 10, 10), "car", 0.5) for i in range(300)]
    steps = [parity.Step(0.0, many), parity.Step(0.1, many), parity.Step(0.2, [])]
    diff = parity.replay(binary, steps, parity.python_tracks(steps, {}), {})
    assert diff.tracks == 3 * 256 and not diff.mismatches


@pytest.mark.parametrize(
    "starts, returns, recovered",
    [([0], [-15], True), ([0], [-15, -12], False), ([0, 8], [-15], False)],
)
def test_recovery_needs_a_unique_pair(binary, parity, starts, returns, recovered):
    """A fast track that turns back overlaps its last box but not its predicted one."""

    def cars(*corners):
        return [Detection((x, y, x + 100, y + 100), "car", 0.5) for x, y in corners]

    steps = [
        parity.Step(0.0, cars(*((0, y) for y in starts))),
        parity.Step(1 / 30, cars(*((40, y) for y in starts))),
        parity.Step(2 / 30, cars(*((x, 0) for x in returns))),
    ]
    options = parity.VARIANTS["recover-last"]
    expected = parity.python_tracks(steps, options)
    new = [t.id for t in expected[-1].tracks if t.id > len(starts)]
    assert len(new) == (0 if recovered else len(returns))
    assert not parity.replay(binary, steps, expected, options).mismatches


def test_comparison_detects_a_wrong_box(parity):
    steps = [parity.Step(0.0, [Detection((0, 0, 10, 10), "car", 0.5)])]
    expected = parity.python_tracks(steps, {})
    row = parity.decode("0 1 0 0 11 10 0.5 1 0 0 0 3 car\n", 1)
    assert parity.compare(expected, row).mismatches
    assert parity.compare(expected, [[]]).mismatches
    # One pixel off is accepted only on a rounding tie.
    row = parity.decode("0 1 1 0 11 10 0.5 1 0 0 0 3 car\n", 1)
    assert parity.compare(expected, row).mismatches
    expected[0].corners[1] = (0.5 - 1e-12, 0.0)
    assert parity.compare(expected, row).rounding_ties == 1


@pytest.mark.parametrize(
    "text, args, error",
    [
        ("frame 1 predict\nframe 0.5 predict\n", [], "Nonmonotonic"),
        ("frame nan predict\nframe 1 predict\n", [], "line 1"),
        ("det 0 0 1 1 0.5 car\n", [], "line 1"),
        ("frame 0 predict\ndet 0 0 1 1 0.5 car\n", [], "line 2"),
        ("frame 0 detect\ndet 0 0 1 car\n", [], "line 2"),
        ("", ["--confirmed-miss-limit", "0"], "must be positive"),
        ("", ["--nope"], "Unknown option"),
    ],
)
def test_rejects_bad_input(binary, text, args, error):
    run = subprocess.run([str(binary), *args], input=text, capture_output=True, text=True)
    assert run.returncode == 2 and error in run.stderr
