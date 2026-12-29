"""Measure how well PerceptLoop 0.8.2 keeps up with live video on this computer.

    python laptop_test.py          the default detector on the CPU
    python laptop_test.py --gpu    also on an NVIDIA GPU (several GB on disk)

The script needs only Python. It puts everything in the folder perceptloop-laptop-test, next to
itself: a virtual environment, the published release, the detector and the demo video. It never
opens the webcam and sends nothing. The results are in one JSON file without your name, computer
name or folder names. Delete the folder to remove everything.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import platform
import shutil
import ssl
import statistics
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from urllib.request import urlopen

VERSION = "0.8.2"
WHEEL = (
    f"https://github.com/salomonhotegni/PerceptLoop/releases/download/v{VERSION}/"
    f"perceptloop-{VERSION}-py3-none-any.whl"
    "#sha256=4fe8a242c34d7bf6eb1a007a5f360e87a57c4c09f17ea4b1b37e35a35d4946f4"
)
VIDEO = "https://www.salomonhotegni.com/projects/perceptloop/demo/scene.mp4"
VIDEO_SHA256 = "6c843334ec1d26b3c9799fcd95c525b6670c08a987e7ee3db367d2fc7e07fc33"
FPS, FRAMES = 30, 5400
FOLDER = Path(__file__).resolve().parent / "perceptloop-laptop-test"
RESULTS = FOLDER / "perceptloop-results.json"
WINDOWS, MAC = os.name == "nt", sys.platform == "darwin"
KEEP = (  # Only these fields of a benchmark report are kept: others can hold folder names.
    "device precision seconds captured dropped processed processed_fps inferred skipped "
    "inference_ms end_to_end_ms narrated tracks_created frame_hw resources"
).split()
PROBE = """
import json, platform, sys, sysconfig
print(json.dumps({"version": list(sys.version_info[:3]), "path": sys.executable,
    "machine": sysconfig.get_platform() if sys.platform == "win32" else platform.machine()}))
"""
STATE = """
import json, psutil
b = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
print(json.dumps({"plugged_in": b.power_plugged if b else None,
    "other_cpu_load_pct": psutil.cpu_percent(interval=3), "ram_gib":
    round(psutil.virtual_memory().total / 2**30, 1), "physical_cores": psutil.cpu_count(False),
    "logical_cores": psutil.cpu_count()}))
"""


class Problem(Exception):
    """Something the user can act on."""


def clean(text: str) -> str:
    """Remove folder names and the user and computer name from an error message."""
    names = {str(FOLDER.parent): "<folder>", str(Path.home()): "<home>"}
    names = {**names, **{k.replace("\\", "\\\\"): v for k, v in names.items()}}
    for name, label in ((getpass.getuser(), "<user>"), (platform.node(), "<computer>")):
        if len(name) > 2:
            names[name] = label
    for name in sorted(names, key=len, reverse=True):
        text = text.replace(name, names[name])
    return text


def output(command: list[str]) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def find_python() -> dict:
    """A Python that PerceptLoop supports, preferably the one running this script."""
    options = [[sys.executable]]
    for minor in (13, 12, 11):
        options.append(["py", f"-3.{minor}"] if WINDOWS else [f"python3.{minor}"])
    for option in options:
        if shutil.which(option[0]):
            text = output([*option, "-c", PROBE])
            found = json.loads(text) if text else {}
            if found and (3, 11) <= tuple(found["version"][:2]) <= (3, 13):
                return found
    raise Problem(
        f"PerceptLoop needs Python 3.11, 3.12 or 3.13, and this is {platform.python_version()}.\n"
        "Install Python 3.13 from https://www.python.org/downloads/ next to the one you have,\n"
        "then run this script again. It finds the right version by itself."
    )


def check_platform(machine: str) -> None:
    if WINDOWS and machine != "win-amd64":
        raise Problem(f"On Windows, PerceptLoop needs the 64-bit x64 Python, not {machine}.")
    if MAC and machine != "arm64":
        raise Problem("The default detector has no package for Intel Macs.")
    if MAC and int(platform.mac_ver()[0].split(".")[0]) < 14:
        raise Problem("The default detector needs macOS 14 or newer.")


def cpu_name() -> str:
    if WINDOWS:
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            return str(winreg.QueryValueEx(handle, "ProcessorNameString")[0]).strip()
    if MAC:
        return output(["sysctl", "-n", "machdep.cpu.brand_string"])
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.machine()


def install(base: str, name: str, extra: str) -> tuple[str, dict]:
    """Install the release in its own environment; returns its Python and the variables to use."""
    folder = FOLDER / name
    python = str(folder / ("Scripts/python.exe" if WINDOWS else "bin/python"))
    ready = folder / f"ready-{VERSION}"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(PYTHONUTF8="1", PERCEPTLOOP_CACHE=str(FOLDER / "models"))
    if not ready.exists():
        print(f"Installing PerceptLoop {VERSION} for the {name.upper()} ...", flush=True)
        done = subprocess.run([base, "-m", "venv", "--clear", str(folder)], env=env)
        if done.returncode:
            raise Problem(
                "Python could not create a virtual environment.\n"
                "On Debian or Ubuntu, install the package python3-venv first."
            )
        pip = [python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
        pip += ["--no-cache-dir", "--only-binary", ":all:", f"perceptloop[{extra}] @ {WHEEL}"]
        if subprocess.run(pip, env=env).returncode:
            raise Problem("The installation failed. The lines above say why.")
        ready.touch()
    if MAC and "SSL_CERT_FILE" not in env:  # Python from python.org starts without certificates.
        env["SSL_CERT_FILE"] = output(
            [python, "-c", "from pip._vendor import certifi; print(certifi.where())"]
        )
    return python, env


def fetch_video(env: dict) -> Path:
    path = FOLDER / "scene.mp4"
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != VIDEO_SHA256:
        print("Downloading the demo video (10 MB) ...", flush=True)
        context = ssl.create_default_context(cafile=env.get("SSL_CERT_FILE") or None)
        with urlopen(VIDEO, timeout=60, context=context) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != VIDEO_SHA256:
            raise Problem("The downloaded demo video is not the expected file. Please try again.")
        path.write_bytes(data)
    return path


def per_minute(trace: Path) -> list[dict]:
    """Whether the computer slows down as it gets warm."""
    minutes: dict[int, list[float]] = {}
    with trace.open(encoding="utf-8") as lines:
        for line in lines:
            frame = json.loads(line)
            minutes.setdefault(frame["frame"] // (60 * FPS), []).append(frame["end_to_end_ms"])
    return [
        {
            "minute": i + 1,
            "processed_pct": round(100 * len(ages) / (60 * FPS), 1),
            "age_ms_p50": round(statistics.median(ages), 1),
        }
        for i, ages in sorted(minutes.items())
    ]


def measure(name: str, python: str, env: dict, video: Path, *options: str) -> dict:
    """Play the video at its own speed and count what PerceptLoop manages to process."""
    print(f"\n{name}: playing a 3-minute video in real time, without a window.", flush=True)
    work = FOLDER / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    command = [python, "-m", "perceptloop", "benchmark", "--source", str(video), "--paced"]
    command += ["--policy", "memory", "--db", str(work / "scene.sqlite"), "--warmup", "5"]
    command += ["--keep-confidence", "0.1", "--narrate", str(work / "narration.txt")]
    command += ["--trace", str(work / "trace.jsonl"), *options]
    state = json.loads(output([python, "-c", STATE]) or "{}")
    if state.get("plugged_in") is False:
        print("  Note: the laptop runs on battery, which can make it slower.")
    result = {"name": name, "options": list(options), "before": state}
    start = shown = time.monotonic()
    with (work / "out").open("wb") as out, (work / "log").open("wb") as log:
        process = subprocess.Popen(command, stdout=out, stderr=log, env=env, cwd=str(work))
        try:
            while process.poll() is None:
                time.sleep(0.5)
                if time.monotonic() - shown >= 30:
                    shown = time.monotonic()
                    print(f"  {round(shown - start)} s ...", flush=True)
                if time.monotonic() - start > 1200:
                    raise Problem("The test took more than 20 minutes and was stopped.")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    text = (work / "out").read_text(encoding="utf-8", errors="replace")
    if process.returncode or "{\n" not in text:
        log_text = (work / "log").read_text(encoding="utf-8", errors="replace")
        result["error"] = clean(log_text[-3000:]) or f"exit code {process.returncode}"
        print("  This test failed:\n" + result["error"])
        if WINDOWS and "DLL" in log_text:
            print("  Installing https://aka.ms/vs/17/release/vc_redist.x64.exe may fix this.")
        return result
    report = json.loads(text[text.index("{\n") :])
    result.update({key: report.get(key) for key in KEEP})
    result["per_minute"] = per_minute(work / "trace.jsonl")
    age = report["end_to_end_ms"]
    share = 100 * report["processed"] / report["captured"]
    print(f"  {share:.1f}% of {report['captured']} frames processed on {report['device']}")
    print(f"  half within {age['p50']:.0f} ms, 95% within {age['p95']:.0f} ms")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--gpu", action="store_true", help="also test an NVIDIA GPU")
    args = parser.parse_args()
    query = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    results: dict = {"perceptloop": VERSION, "date": date.today().isoformat(), "runs": []}
    failed = False
    try:
        base = find_python()
        check_platform(base["machine"])
        gpu = output(query)
        if args.gpu and not gpu:
            raise Problem("No NVIDIA GPU was found. Run the script again without --gpu.")
        results["computer"] = {
            "system": platform.system(),
            "release": platform.mac_ver()[0] or platform.release(),
            "build": platform.version() if WINDOWS else None,
            "machine": base["machine"],
            "python": ".".join(map(str, base["version"])),
            "cpu": cpu_name(),
            "nvidia_gpu": gpu.splitlines(),
        }
        FOLDER.mkdir(exist_ok=True)
        python, env = install(base["path"], "cpu", "yolox")
        video = fetch_video(env)
        print("\nFor a fair result, plug the laptop in, close other programs and leave it alone.")
        first = measure("YOLOX-S on the CPU", python, env, video, "--device", "cpu")
        results["runs"].append(first)
        if "error" not in first and first["dropped"] > 0.05 * first["captured"]:
            options = ("--device", "cpu", "--backend", "yolox-tiny")
            smaller = measure("The smaller YOLOX-Tiny on the CPU", python, env, video, *options)
            results["runs"].append(smaller)
        if args.gpu:
            python, env = install(base["path"], "gpu", "yolox-cuda")
            for name, backend in (("YOLOX-S", "yolox-s"), ("RF-DETR Medium", "rfdetr-m")):
                options = ("--device", "cuda", "--backend", backend)
                run = measure(f"{name} on the NVIDIA GPU", python, env, video, *options)
                results["runs"].append(run)
        failed = any("error" in run for run in results["runs"])
    except KeyboardInterrupt:
        results["error"], failed = "stopped by the user", True
        print("\nStopped.")
    except (Problem, OSError, ValueError) as error:
        results["error"], failed = clean(f"{type(error).__name__}: {error}"), True
        print(f"\n{error}")
    shutil.rmtree(FOLDER / "work", ignore_errors=True)
    if not results["runs"]:
        print("\nNothing was measured, so there is no results file.")
    else:
        RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nResults: {RESULTS}\nPlease send this file. Then you can delete the folder.")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
