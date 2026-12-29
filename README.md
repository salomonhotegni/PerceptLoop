# PerceptLoop

[![Release](https://img.shields.io/github/v/release/salomonhotegni/PerceptLoop)](https://github.com/salomonhotegni/PerceptLoop/releases/latest)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

PerceptLoop detects, tracks and remembers objects in live or recorded video, in real time. It can describe events as they happen and answer questions about what it saw. It is a research prototype for studying when to run a detector, how to keep tracks between detections, and what to retain in memory.

**Real time, measured.** On a three-minute 1280 × 720 video played at 30 frames per second, with the default YOLOX-S detector, memory and narration on, PerceptLoop 0.8.2 processed all 5,400 frames on an NVIDIA A100, half of them within 14 ms of being read. On 4 CPU cores it processed 96% of the frames, half within 25 ms. On the CPU of a [powerful Windows laptop](docs/benchmarking.md#real-time-on-a-laptop) it processed 97%, half within 34 ms. When it cannot keep up, it drops old frames, counts them and stays live. [Conditions and more results](docs/benchmarking.md#real-time-with-release-082)

- **Detect and track.** Run YOLOX, RF-DETR or TorchVision SSDLite on CPU or CUDA, on every frame or only when needed, with fixed, motion-based or resource-aware scheduling. Capture drops are counted separately from deliberate skips.
- **Remember.** Opt in to SQLite to recall objects and query a scene. Inferred object returns and relationships are hypotheses.
- **Narrate and ask.** Get a plain-language line per event as the video plays, and ask free-form questions with a language model you choose.
- **Measure.** Benchmark frame age, drops and detector time on your own video, or [test your computer](docs/benchmarking.md#real-time-on-a-laptop) with one script. Accuracy is evaluated on [driving](docs/kitti.md) and [indoor](docs/indoor.md) video.
- **Run in C++ (experimental).** The [C++ runtime](docs/cpp_runtime.md) has the detector and tracker on ONNX Runtime and TensorRT. It is not in the Python package.

## Install

Use Python 3.11–3.13 in a virtual environment. Install the latest release from GitHub:

```bash
python -m pip install "perceptloop[yolox] @ git+https://github.com/salomonhotegni/PerceptLoop.git@v0.8.2"
perceptloop --version
```

This installs the `perceptloop` command and the packages for the default detector, YOLOX-S, on the CPU. For an NVIDIA GPU, see [Run on your video](#run-on-your-video).

Or download `perceptloop-0.8.2-py3-none-any.whl` from the [latest release](https://github.com/salomonhotegni/PerceptLoop/releases/latest), verify it against `SHA256SUMS`, and run `python -m pip install "./perceptloop-0.8.2-py3-none-any.whl[yolox]"`.

**Upgrading from 0.2.0:** the default detector changed from SSDLite to YOLOX-S, so install the `yolox` packages as above. To keep the old behavior, add `--backend ssdlite` to `run` and `benchmark`.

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

## Run on your video

From the checkout, install the detector packages and run:

```bash
python -m pip install ".[yolox]"         # CPU
python -m pip install ".[yolox-cuda]"    # NVIDIA GPU with a driver for CUDA 13
python -m perceptloop doctor
python -m perceptloop run --source video.mp4 --tracking
```

Install only one of the two. Give `yolox-cuda` its own virtual environment, because its CUDA 13 libraries overwrite those of the CUDA build of PyTorch. With `yolox`, detection runs on the CPU even if the machine has a GPU. ONNX Runtime has no package for Intel Macs or for macOS before 14. There, use [SSDLite](#run-ssdlite-on-your-video).

Replace `video.mp4` with a local video. Use `--source webcam` for a camera and `--headless` to skip display. The default detector is YOLOX-S on ONNX Runtime. The first run downloads the [official file](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) (Apache-2.0, 20 to 220 MB depending on the model) to `.cache/yolox/` or `PERCEPTLOOP_CACHE` and checks its digest. For disconnected use, put the file there yourself.

**Recommended for memory and narration:** add `--keep-confidence 0.1`, and [`--fixed-camera`](#keep-identities-with-a-fixed-camera) if the camera does not move. On [100 indoor videos from a fixed camera](docs/indoor.md), YOLOX-S with `--keep-confidence 0.1` found 40% of the labelled objects. SSDLite, the default until 0.2.0, found 16% without it and wrote more narration lines.

**With an NVIDIA GPU, also add `--backend rfdetr-m`.** RF-DETR Medium found 60% of the labelled objects on the same videos. On an A100 it kept up with 30 FPS video, even when it ran on every frame. On a [laptop GPU with 4 GB](docs/benchmarking.md#real-time-on-a-laptop) it processed 95% of the frames with the memory policy. On a CPU, stay with YOLOX-S: RF-DETR dropped 43% of the frames on 8 cores.

### Choose a detector

Set `--backend` to `yolox-tiny`, `yolox-s`, `yolox-m`, `yolox-l`, `rfdetr-m` or `ssdlite`. Median detector time on the 1280 × 720 demo video, one run each with the default input:

| Backend | A100 | CPU, 8 cores |
|---|---|---|
| `yolox-tiny` | 5.2 ms | 17 ms |
| `yolox-s` (default) | 5.5 ms | 24 ms |
| `yolox-m` | 7.1 ms | 54 ms |
| `yolox-l` | 9.1 ms | 105 ms |
| `rfdetr-m` | 10.4 ms | 120 ms |
| `ssdlite` | 13.4 ms | 18 ms |

The GPU time of `rfdetr-m` comes from a later run in paced playback, where `yolox-l` took 10.0 ms.

`rfdetr-m` is [RF-DETR Medium](https://github.com/roboflow/rf-detr) by Roboflow. It uses the same packages as YOLOX. The first run downloads a 121 MB file, converted to ONNX for PerceptLoop, from the [0.5.0 release](https://github.com/salomonhotegni/PerceptLoop/releases/tag/v0.5.0) and checks its digest. The input is always 576 × 576, so `--input` does not apply. Roboflow releases the weights under Apache-2.0. They were [pretrained on Objects365](https://arxiv.org/html/2511.09554v2), a dataset with its own terms, so check those before commercial use.

With fewer cores YOLOX is slower: `yolox-s` takes about 37 ms on 4 cores and 70 ms on 2. The CPU column in the 0.3.0 README was too low for YOLOX-S, M and L, because ONNX Runtime had used more than 8 cores.

By default YOLOX scales the longer side of the frame to 640 pixels. For small objects or very wide video, raise it with `--input`, in multiples of 32. For ordinary indoor video, a larger model [helps more than a larger input](docs/indoor.md#larger-models-and-inputs).

```bash
python -m perceptloop run --source drive.mp4 --input 1248x384 --confidence 0.6 --tracking
```

YOLOX finds small and distant objects that SSDLite misses. On [KITTI driving video](docs/kitti.md), YOLOX-S scored 57.7 mean HOTA and SSDLite 17.7, both on the whole frame with tuned settings, and YOLOX-S with a large input. On 1,000 labelled 1280 × 720 frames from BDD100K dashcam videos, with the default input and a threshold of 0.4, YOLOX-S found 34% of the labelled objects and SSDLite 7%. About three quarters of the detections were correct for both (79% and 74%).

YOLOX is not better on every video. On the demo video, which shows large drawn objects, YOLOX-S lost the teddy bear more often than SSDLite and `--narrate` wrote more lines. Try both on your own footage.

YOLOX and RF-DETR work with tracking, memory, narration and every policy, always in FP32. Hybrid and adaptive appearance, `--size` and `--cuda-byte-upload` need SSDLite. If you use one of them, or the `endurance` profile, without `--backend`, PerceptLoop selects SSDLite and says so.

### Run SSDLite on your video

SSDLite uses PyTorch 2.6.0 and TorchVision 0.21.0. Install the CPU builds using the commands below. For an NVIDIA setup compatible with CUDA 12.6, use the `cu126` index in place of `cpu` and run with `--device cuda`.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[detector]"
python -m perceptloop run --source video.mp4 --backend ssdlite --device cpu --tracking
```

On first inference, TorchVision downloads the COCO checkpoint unless it is cached. For disconnected use, place the [official checkpoint](https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth) in `.cache/checkpoints/` under its original filename. [Checkpoint digest and hardware profiles](docs/hardware_profiles.md)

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
   55.2 s  cup #1 moved
   93.6 s  teddy bear #10 is no longer seen
  108.0 s  teddy bear #10 reappeared
  142.4 s  teddy bear #10 is no longer seen
  155.9 s  teddy bear #10 reappeared
```

A change is narrated once it has lasted two seconds, so an object that flickers does not fill the output. The line then carries the time the change began, and waiting changes are written when the video ends. Set another wait with `--narrate-after SECONDS`. With 0, every change is written at once.

With object memory (`--db` or the memory policy), lines use object IDs that persist in the database. Without memory, `--narrate` turns on tracking and uses track IDs. Video files are stamped with the source second and live sources with the local time. Lines report what the detector, tracker and memory conclude. An object that is no longer seen may still be there, and a new ID may be an object seen before.

An object that returns within 30 seconds is recognized by its colors and its place, and usually keeps its ID. The place is corrected when the camera moves. The tracker also compares looks, so that an ID does not jump to a similar object that covers the first. On [200 indoor videos](docs/indoor.md#overlapping-objects) from a fixed camera, with `--keep-confidence 0.1`, each object got 1.13 IDs on average with YOLOX-S and 1.25 with RF-DETR, where 1 is ideal. On 200 others with a moving camera it was 1.34 and 1.55. Objects that look much the same can still be mixed up. With a fixed camera, 2% to 4% of the IDs mixed two objects, with a moving one 8% to 10%, and in traffic 2% to 4%.

### Keep identities with a fixed camera

If the camera does not move, add `--fixed-camera`. An object that comes back to the same place within 30 seconds then keeps its ID, even if the detector is unsure or its colors changed a little. So does an object that was lost for up to two seconds while it moved a short way. It also [shortens the delay](docs/indoor.md#places-corrected-for-camera-motion), because the camera motion is then not estimated. Do not use it with a moving camera. A similar object put in the same place can be taken for the old one.

```bash
python -m perceptloop run --source webcam --policy memory --db desk.sqlite --narrate --keep-confidence 0.1 --fixed-camera
```

On [100 indoor videos](docs/indoor.md#narration-and-fixed-cameras), the two-second wait cut the narration from 147 to 41 lines per minute, and `--fixed-camera` to 36. It also lowered the IDs per object from 2.0 to 1.4. [Later changes](docs/indoor.md#returning-objects) brought that to 1.2 with YOLOX-S, and from 1.7 to 1.2 with RF-DETR.

### Keep wavering objects

An object whose score wavers around the threshold keeps disappearing and coming back. `--keep-confidence 0.1` lets weaker detections continue a track that is already confirmed. They never start one.

```bash
python -m perceptloop run --source video.mp4 --policy memory --db desk.sqlite --narrate --keep-confidence 0.1
```

On [100 indoor videos](docs/indoor.md) it kept objects under one identity more often with YOLOX-S, but a few more tracks matched no labelled object. The option is off by default. The effect on tracking accuracy is [small on KITTI](docs/kitti.md#weak-detections).

## Ask questions

`perceptloop ask` answers a free-form question about a memory database with a language model. Collect a database with `--db` first, then ask:

```bash
python -m perceptloop run --source video.mp4 --policy memory --db desk.sqlite --headless
python -m perceptloop ask --db desk.sqlite "Where did the teddy bear go, and when?"
```

The answer goes to stdout. The provider, the model that answered and the token counts go to stderr. Add `--json` for a structured result.

Everyone who installs PerceptLoop chooses a provider and uses their own account. No key or account is built in. The default is Amazon Ergo 1.0 on Amazon Bedrock.

| Provider | Install from the checkout | Credentials | Default model |
|---|---|---|---|
| `bedrock` (default) | `python -m pip install ".[bedrock]"` | Your AWS credentials (`aws configure`, `aws sso login`, `AWS_PROFILE`) or a Bedrock API key in `AWS_BEARER_TOKEN_BEDROCK` | `global.amazon.ergo-1.0` |
| `anthropic` | `python -m pip install ".[anthropic]"` | `ant auth login` or `ANTHROPIC_API_KEY` | `claude-opus-5-6` |
| `openai` | nothing extra | `PERCEPTLOOP_OPENAI_API_KEY`, or `OPENAI_API_KEY` for api.openai.com | none, pass `--model` |

Choose per command with `--provider` and `--model`, or set defaults in your environment. Flags take precedence.

```bash
export PERCEPTLOOP_ASK_PROVIDER=openai    # bedrock, anthropic or openai
export PERCEPTLOOP_OPENAI_BASE_URL=http://localhost:11434/v1
export PERCEPTLOOP_OPENAI_MODEL=llama3.1
```

`PERCEPTLOOP_BEDROCK_MODEL` and `PERCEPTLOOP_ANTHROPIC_MODEL` replace those providers' default models in the same way.

- **Bedrock.** Pass `--region` or set `AWS_REGION`, and use `--aws-profile` for a named profile. Your IAM identity needs permission to invoke the model. Ergo runs only through a cross-Region inference profile: `global.amazon.ergo-1.0` (the default) or `us.amazon.ergo-1.0` to keep processing in US Regions. The [Ergo model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html) lists zero data retention. Other Bedrock models that support the Converse API work with `--model`.
- **Anthropic.** Sign in:

  ```bash
  ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
  ```

  The default `claude-opus-5-6` needs 30-day data retention on your Anthropic organization. Under zero data retention, use `--model claude-opus-5-5`. For current Claude models, PerceptLoop turns on Anthropic's server-side refusal fallback, so another Claude model can answer if the first one declines. The stderr line names the model that answered.
- **OpenAI-compatible.** `--base-url` accepts any server with a `/chat/completions` endpoint, such as OpenAI, OpenRouter, Google Gemini's OpenAI-compatible endpoint, or a local Ollama, vLLM or LM Studio server. `OPENAI_API_KEY` is sent only to api.openai.com. For other hosts, set `PERCEPTLOOP_OPENAI_API_KEY`. Keys are never sent over plain HTTP to a remote host. The answer length limit is the server's default unless you pass `--max-tokens`.

**What is sent.** `ask` sends your question and a text extract of the retained records: labels, object and session IDs, source times, local processing times, boxes, and confidence and match scores. It never sends images, appearance descriptors or file paths, and the database contains no people. Run with `--dry-run` to print the exact request without contacting a provider. Routine sightings are summarized per object, and only the newest `--max-events` notable events (default 1,000) are included. Your provider's terms and data policies apply. Answers can be wrong, so check important ones with `perceptloop scene` or `recall`.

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
- [C++ detector and tracker](docs/cpp_runtime.md) (experimental)
- [Accuracy on KITTI driving video](docs/kitti.md)
- [Detection and memory on indoor video](docs/indoor.md)
- [Contributor instructions](AGENTS.md)

## Release status and licensing

PerceptLoop is a research prototype released under the [MIT License](LICENSE). The license covers the PerceptLoop source code only. Model checkpoints and third-party datasets are separate from the source checkout. Review their terms for your intended use. [Model and data notes](docs/local_release.md#privacy-and-terms)
