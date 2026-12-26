"""Build twice from an explicit runtime file list, then verify the local wheel."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

MODULES = """
__init__ __main__ adaptive ask async_detector calibration camera cli core crop_ranker
datasets embeddings enrollment episodes flow gallery inference memory monitoring narration pipeline
recovery retrieval rfdetr scene scheduling statistics streaming tracking value views
yolox
""".split()
PROFILES = ("cpu", "local_4gb", "a100", "endurance")
FILES = (
    {f"perceptloop/{m}.py" for m in MODULES}
    | {f"perceptloop/configs/hardware/{p}.yaml" for p in PROFILES}
    | {"perceptloop/scene.html"}
)


def audit(wheel: Path, version: str) -> None:
    metadata = {
        f"perceptloop-{version}.dist-info/{f}"
        for f in ("METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD")
    }
    expected = FILES | metadata
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        if set(names) != expected or len(names) != len(expected) or archive.testzip():
            raise ValueError("Unexpected wheel contents or corrupt archive")
        for name in FILES:
            if archive.read(name) != (Path("src") / name).read_bytes():
                raise ValueError(f"Wheel differs from source: {name}")


def build(stage: Path, version: str) -> Path:
    stage.mkdir()
    shutil.copyfile("pyproject.toml", stage / "pyproject.toml")
    for name in sorted(FILES):
        dest = stage / "src" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path("src") / name, dest)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-index",
            "--no-deps",
            "--no-build-isolation",
            "--no-cache-dir",
            "-q",
            ".",
        ],
        cwd=stage,
        check=True,
        env=os.environ | {"SOURCE_DATE_EPOCH": "1704067200"},
    )
    wheel = stage / f"perceptloop-{version}-py3-none-any.whl"
    audit(wheel, version)
    return wheel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    if sys.prefix == sys.base_prefix:
        parser.error("Use a project virtual environment")
    with tempfile.TemporaryDirectory() as tmp:
        first = build(Path(tmp) / "first", version)
        second = build(Path(tmp) / "second", version)
        if first.read_bytes() != second.read_bytes():
            raise RuntimeError("Independent builds differ")
        args.output.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(first, args.output / first.name)
    for path in ("scripts/smoke.py", "docs/local_release.md", "configs/release-win313.txt"):
        shutil.copyfile(path, args.output / Path(path).name)
    info = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.iterdir())
    }
    (args.output / "SHA256SUMS").write_text(
        "".join(f"{h}  {n}\n" for n, h in info.items()), encoding="ascii"
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
