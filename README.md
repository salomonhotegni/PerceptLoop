# PerceptLoop

[![Release](https://img.shields.io/github/v/release/salomonhotegni/PerceptLoop)](https://github.com/salomonhotegni/PerceptLoop/releases/latest)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

PerceptLoop is a Python research tool for detecting and tracking objects in local video. It compares when to run a detector, how to keep tracks between detections, and when to retain observations in SQLite. Use it with a camera or a video file, or run a headless benchmark that reports frame counts, detector time, and frame age.

- Run TorchVision SSDLite on CPU or CUDA. The mock backend provides a camera-free check with a generated video.
- Compare full inference with fixed, motion-based, and resource-aware scheduling. Track objects between detector calls and count capture drops separately from deliberate skips.
- Opt in to SQLite for object recall and scene queries. Treat inferred object returns and relationships as hypotheses.

## Install

Use Python 3.11–3.13 in a virtual environment. Install the latest release from GitHub:

```bash
python -m pip install "git+https://github.com/salomonhotegni/PerceptLoop.git@v0.1.1"
perceptloop --version
```

Or download `perceptloop-0.1.1-py3-none-any.whl` from the [latest release](https://github.com/salomonhotegni/PerceptLoop/releases/latest), verify it against `SHA256SUMS`, and run `python -m pip install perceptloop-0.1.1-py3-none-any.whl`. Either way installs the `perceptloop` command. To run real detection, add the detector packages as described in [Run SSDLite on your video](#run-ssdlite-on-your-video).

## Quickstart

Clone the repository to run the camera-free smoke check. Use Python 3.11–3.13 with `venv` and pip. This check uses the mock backend and requires no camera, GPU, dataset, or model weights.

```bash
git clone https://github.com/salomonhotegni/PerceptLoop.git
cd PerceptLoop
```

### Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python scripts/smoke.py --profile cpu
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe scripts/smoke.py --profile cpu
```

Expect 30 captured, processed, and inferred frames with zero drops. The smoke check generates a temporary MJPEG clip and deletes it afterward. In the examples below, use your virtual environment's Python executable.

## Run SSDLite on your video

The project pins PyTorch 2.6.0 and TorchVision 0.21.0. Install the CPU builds using the commands below. For an NVIDIA setup compatible with CUDA 12.6, use the `cu126` index in place of `cpu` and run with `--device cuda`.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[detector]"
python -m perceptloop doctor
python -m perceptloop run --source video.mp4 --device cpu --tracking
```

Replace `video.mp4` with a local video. Use `--source webcam` for a camera and `--headless` to skip display. On first inference, TorchVision downloads the COCO checkpoint unless it is cached. For disconnected use, place the [official checkpoint](https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth) in `.cache/checkpoints/` under its original filename. Use `PERCEPTLOOP_CACHE` to choose another cache directory. [Checkpoint digest and hardware profiles](docs/hardware_profiles.md)

## Record annotated video

Add `--record` to save the boxes, track labels and status line as a video. It works with `--headless`, so you can record on a machine without a display.

```bash
python -m perceptloop run --source video.mp4 --tracking --headless --record tracked.avi
ffmpeg -i tracked.avi -c:v libx264 -pix_fmt yuv420p -movflags +faststart tracked.mp4
```

The file must not already exist. `.avi` (MJPG) and `.mp4` (MPEG-4 Part 2) keep up with paced playback. `.webm` (VP8) plays directly in browsers but encodes slowly enough to drop frames. The optional `ffmpeg` step converts a recording to H.264 for browsers and video sites. The recording contains only processed frames, so frames dropped during capture are missing from it.

## Narrate events

Add `--narrate` to `run` or `benchmark` to get one plain-language line per notable event as the video plays. Lines go to stderr, or to a new text file if you give a path. The JSON result on stdout is unchanged.

```bash
python -m perceptloop run --source video.mp4 --policy memory --db desk.sqlite --narrate
```

```text
    0.1 s  cup #1 appeared
   47.6 s  cup #1 is missing from where it was
   47.6 s  cup #7 appeared
   47.7 s  cup #1 is no longer tracked
   50.5 s  cup #1 reappeared
```

With object memory (`--db` or the memory policy), lines follow memory events and use object IDs that persist in the database: appeared, moved, missing, back where it was, reappeared, no longer tracked and identity uncertain. Without memory, `--narrate` turns on tracking and reports confirmed tracks appearing and leaving, with track IDs. Video files are stamped with the source second and live sources with the local time. The same event for the same object is not repeated within two seconds. Lines report what the detector, tracker and memory conclude. A missing or lost object may still be there, and a new ID may be an object seen before.

## Measure paced playback

```bash
python -m perceptloop benchmark --source video.mp4 --paced --profile local_4gb --tracking
```

The benchmark writes JSON to stdout and logs to stderr. With `--paced`, frames arrive at the video's nominal frame rate. With the default offline benchmark mode, the pipeline processes frames as fast as it can. Compare paced frame age and drops at the same source rate and use offline throughput for offline comparisons. [Benchmark guide](docs/benchmarking.md)

On an NVIDIA A100 80 GB PCIe, two matched pairs of two-minute annotated replays at 30 FPS showed **10.7% and 10.9% lower mean detector time** with `--cuda-byte-upload` versus the preview-warmed FP32 control. All four runs processed 3,600 frames each with zero drops and identical tracking output. The comparison used `--warmup 5 --warmup-preview` in both arms. These figures describe the tested replay and configuration. [DS4E benchmark notes and commands](docs/ds4e_a100.md#opt-in-ssdlite-startup-and-byte-upload)

## Object memory and privacy

```bash
python -m perceptloop run --source video.mp4 --policy memory --db desk.sqlite
python -m perceptloop recall --db desk.sqlite --limit 10
```

Use a dedicated database per scene. A database file is written only when you provide `--db`. Traces require `--trace` and can contain labels, locations, and timing. Keep databases, traces, and exports private. Person tracks are excluded from appearance matching. [Object memory](docs/object_memory.md) · [Scene memory](docs/scene_memory.md)

## Development

```bash
python -m pip install -e ".[dev]"
python -m ruff format --check .
python -m ruff check .
python -m pytest -q
python scripts/smoke.py --profile cpu
```

- [Architecture and runtime contracts](docs/architecture.md)
- [Research plan and roadmap](docs/development_roadmap.md)
- [Endurance protocol and measured limits](docs/endurance.md)
- [Contributor instructions](AGENTS.md)

## Release status and licensing

PerceptLoop is a research prototype released under the [MIT License](LICENSE). The license covers the PerceptLoop source code only. Model checkpoints and third-party datasets are separate from the source checkout. Review their terms for your intended use. [Model and data notes](docs/local_release.md#privacy-and-terms)
