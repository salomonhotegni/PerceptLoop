import sys
import zipfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import pytest

from perceptloop.cli import main
from perceptloop.core import PROFILES, settings


def test_version_without_model_load(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["perceptloop", "--version"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"PerceptLoop {version('perceptloop')}"


def test_release_profiles(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from local_release import PROFILES as packaged

    assert set(packaged) == set(PROFILES)
    for name in ("cpu", "a100", "local_4gb"):
        assert settings(name).policy == "full"
    cfg = settings("endurance")
    assert cfg.match_calibration is None and not cfg.defer_identity
    assert cfg.device == "auto" and cfg.precision == "fp32"
    assert cfg.policy == "resource" and cfg.async_inference and cfg.appearance == "adaptive"
    assert cfg.fast_retrieval and cfg.robust_memory and cfg.selective_recovery
    assert cfg.event_driven and cfg.deadline_aware and cfg.deadline_ms == 200
    assert (cfg.memory_capacity, cfg.history_capacity, cfg.long_reid_hours) == (512, 8192, 3)
    assert asdict(settings("endurance", device="cpu")) == asdict(cfg) | {"device": "cpu"}


def test_wheel_audit_rejects_personal_files(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from local_release import FILES, audit

    path = tmp_path / "example.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name in FILES:
            archive.write(Path("src") / name, name)
        for key in ("METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD"):
            archive.writestr(f"perceptloop-1.dist-info/{key}", "")
    audit(path, "1")
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("perceptloop/configs/hardware/desk.local.yaml", "device: cpu")
    with pytest.raises(ValueError, match="Unexpected wheel"):
        audit(path, "1")
