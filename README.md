# PerceptLoop

**Resource-Aware Real-Time Visual Intelligence with Persistent Object Memory**

*Perceive. Remember. Adapt.*

**Local release 0.1.1** · [Install and replay](docs/local_release.md) · [Verification record](docs/release_verification.md) · [Local wheel folder](dist/local-0.1.1/)

Start with the camera-free example in the guide. Full inference remains the default. Use the optional endurance profile for paced SSDLite experiments. The local bundle excludes weights, data and calibration files.

The [embedding study](docs/embeddings.md) compares color, SSDLite, their combination and two pretrained crop encoders. [Explore object returns and detector failures](runs/embeddings12/report.html) in the local report.

The [appearance gallery](docs/gallery.md) optionally retains several views of each non-person object. [Open the return comparison](runs/gallery11/report.html) to explore the effect of enrollment length, matching thresholds and gallery size.

Use [scene memory](docs/scene_memory.md) to ask where an object was last measured and inspect changes in a local timeline. Open the [scripted desk example](runs/scene10/example/scene.html) or the [DAVIS detector replay](runs/scene10/sheep.html) on this machine.

Use [motion compensation](docs/motion.md) with `--flow` to estimate object and camera translation between detector calls. [Open the Milestone 9 dashboard](runs/motion9/report.html) to compare individual clips and paced playback.

The [asynchronous inference guide](docs/realtime.md) covers the optional detector worker, delayed tracker updates and 30/60 FPS playback. [Open the local latency dashboard](runs/realtime8/report.html).

The [signal comparison](docs/robustness.md) tests whether motion, memory and uncertainty help beyond a timer. [Open the Milestone 7 dashboard](runs/robust7/study/report.html) to inspect tracking and paced playback.

The [learned scheduling experiment](docs/learned_scheduling.md) trains a compact JSON predictor and compares it against fixed, resource-aware and call-matched uniform sampling at three budgets. [Open the combined local report](runs/value6/report.html).

The [natural-video study](docs/scientific_evaluation.md) compares eight policies on held-out clips. Open [the local interactive report](runs/davis5/report.html) after running the study. Generated reports stay on this machine.

PerceptLoop studies how often a video system needs fresh predictions. The default runs SSDLite on every dequeued frame. Compare full, fixed, motion, memory, uncertainty and resource-aware scheduling with Kalman tracking. Persist object observations in a local SQLite database when needed. Queue drops and deliberate detector skips are counted separately.

## Start here on this machine

From any Windows PowerShell prompt on this machine, use the installed environment without changing execution policy.

```powershell
Set-Location -LiteralPath 'C:\Users\shote\Documents\PerceptLoop'
.\.venv\Scripts\perceptloop doctor
.\.venv\Scripts\perceptloop run --source webcam --policy resource --budget-hz 6 --warmup 5
```

Press Q or Esc to close. Use Ctrl+C for a headless run. No webcam footage is written. For a camera-free check use `.\.venv\Scripts\python scripts/smoke.py`.

## Fresh installation

Use 64-bit Python 3.13 (tested on 3.13.2). These PowerShell commands change PATH only in the current shell. On Linux use python3 and source .venv/bin/activate instead.

```powershell
python -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
python -m pip install -e ".[dev]"
python scripts/smoke.py
```

For real detection, install the matching pair first. For CPU-only machines replace cu126 with cpu in the index URL. The detector extra supplies the pinned Pillow version.

```powershell
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e ".[detector,dev,monitor]"
python -m pip check
perceptloop doctor
```

On first real use TorchVision downloads the COCO_V1 checkpoint unless cached. For disconnected use place [the official file](https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth) under .cache/checkpoints with its original filename. Set PERCEPTLOOP_CACHE to relocate the cache root. Only use trusted files. See [model and hardware notes](docs/hardware_profiles.md) for terms and digest.

## Run and measure

```powershell
perceptloop run --source webcam --device cpu --camera 0
perceptloop run --source video.mp4 --profile local_4gb
perceptloop run --source webcam --width 1280 --height 720 --size 320 --confidence 0.4 --buffer 2
perceptloop run --source webcam --headless --limit 120
perceptloop benchmark --source video.mp4 --profile local_4gb
perceptloop benchmark --source video.mp4 --paced --backend mock
python scripts/smoke.py --frames 120 --backend ssdlite --device cuda
```

Replace video.mp4 with a local path. File playback uses nominal FPS. Benchmark defaults to headless unrestricted file decoding. A webcam is always live. JSON goes to stdout and logs to stderr. A mock box is synthetic. Use --config path.local.yaml to override any [profile fields](src/perceptloop/configs/hardware/local_4gb.yaml). Explicit CLI options win. Capture dimensions are camera requests. File frames retain their source dimensions. Detector sizes from 320 to 640 in steps of 32 are accepted, with only 320 recommended.

## Tracking and scheduling

With the environment active, try the same local video under different policies.

```powershell
perceptloop run --source webcam --tracking --warmup 5
perceptloop run --source video.mp4 --policy fixed --interval 5
perceptloop run --source video.mp4 --policy motion --motion-threshold 0.02 --refresh-ms 500
New-Item -ItemType Directory -Force runs
perceptloop benchmark --source video.mp4 --policy motion --warmup 10 --trace runs/motion.jsonl
python scripts/compare.py
```

Non-full policies always track. In the display, **obs** means a matched detection and **pred last** marks a predicted box with the last detector confidence. IDs are local to the current stream. A trace uses a new file under an existing directory and refuses to overwrite an existing file. Traces can contain sensitive object labels, positions and timing. Store privately. No frames are saved.

The optional monitor extra enables NVIDIA utilization on supported machines. See [temporal evaluation](docs/temporal_evaluation.md) for reproduction commands, measured trade-offs and limitations.

## Resource-aware inference

```powershell
.\.venv\Scripts\perceptloop run --source webcam --policy uncertainty
.\.venv\Scripts\perceptloop run --source webcam --policy resource --budget-hz 6 --compute-ms 500 --roi
.\.venv\Scripts\perceptloop run --source webcam --policy resource --appearance hybrid
.\.venv\Scripts\python scripts/budgets.py runs/study --eval-python .venv-eval\Scripts\python.exe
```

Budget targets are soft. A full-frame refresh takes priority. ROI and learned appearance are independent experiments and default off. Use a separate database for hybrid descriptors. The study command needs the [TrackEval environment](docs/temporal_evaluation.md) for quality metrics. Omit --eval-python for the core-only run. See the [resource policy and measured results](docs/resource_inference.md).

## Object memory

Use one dedicated database per scene and a single writer. Stop the run with Q before inspecting results. The first command below opts in to storing non-person observations locally.

```powershell
New-Item -ItemType Directory -Force private
perceptloop run --source webcam --policy memory --db private/desk.sqlite
perceptloop recall --db private/desk.sqlite --limit 10
perceptloop recall --db private/desk.sqlite --label cup --history
python scripts/reentry.py
```

O followed by a number is the object ID. The number after # is the stream's track ID. A match across tracks is a hypothesis from a color histogram. Similar objects can be confused. Use --policy memory without --db for temporary memory, or add --db to any policy to record its observations. To remove an object and its events, use `perceptloop forget --db private/desk.sqlite --id 1` with the intended ID. This does not edit separate traces or backups.

See [memory design and evaluation](docs/object_memory.md) for retention, privacy, re-entry errors and natural-video checks.

## Robust visual memory

The optional [identity recovery mode](docs/identity.md) retains up to 16 high-confidence color views per non-person object. Use `--robust-memory --long-reid-hours 2` with color or adaptive appearance. For large histories, add [`--fast-retrieval`](docs/retrieval.md) to batch SQLite reads and reuse a bounded CPU cache. Persistence requires an explicit database.

## Learned crop placement

The optional [crop ranking study](docs/crop_selection.md) compares placement rules with equal detector-pass counts. To run the fitted ranker, add `--crop-model runs/crops17/crop.json` to `--selective-recovery`. Without a model the existing heuristic chooses the crop.

## Selective recovery

Use `--selective-recovery` to budget extra detections and position them using memory, tracks and local motion. This enables temporary memory even with the full policy. The original `--recovery` option always requests the center crop when eligible. Select one mode at a time. See the [three-mode study](docs/selective.md).

## Experimental coverage recovery

Add `--recovery` to a run or benchmark to supplement eligible full-frame detections with one square center crop. The [coverage study](docs/coverage.md) found four more covered trials from one motorcycle reference, with substantial extra detector time. Recovery is off by default.

## Match confidence

The optional [confidence check](docs/confidence.md) prevented the earlier car mix-up in replay. Color remains the recommended default. To enable the check, supply `--match-calibration` with the study's calibration JSON. The default cutoff is 0.80.

## Experimental adaptive memory

Color remains the recommended default. The [adaptive memory study](docs/adaptive.md) found one false link between different cars. Try the experimental matcher in temporary memory from the project directory on Windows.

```powershell
.\.venv\Scripts\python.exe -m perceptloop run --source webcam --policy resource --async-inference --appearance adaptive --embedding-budget 2
```

## Validated identity default

Keep immediate assignment for local use. The [independent validation](docs/independent.md) found that waiting for stronger evidence cost short-window coverage and added false matches in controlled tests. Use `--no-defer-identity` to override a profile that enables deferral.

## Deferred object identity

With robust memory enabled, add `--defer-identity` to let a confirmed track wait for stronger observations before creating a new object. Short appearances can end before an ID is assigned. See the [permanence study](docs/permanence.md) and the [proposed local finish line](docs/development_roadmap.md#proposed-local-finish-line).

## Event-driven delivery

Add `--event-driven` to an asynchronous run to apply finished detector results between frames. Use `--no-event-driven` for frame polling. The [delivery study](docs/delivery.md) compares collection, tracker and memory updates, first corrected output, CPU cost and annotated target coverage.

## Deadline-aware inference

Add `--deadline-aware` to an asynchronous resource run to estimate primary delivery time and check optional crops after the first pass. The deadline defaults to 250 ms. Use `--deadline-ms` to set it for either policy. See the [deadline study](docs/deadline.md) for a comparison with annotated coverage.

## Sustained replay

Use the [file-backed endurance study](docs/sustained.md) to compare scalar and cached retrieval on paced video. The local report separates frame age, detector delivery, database updates and memory usage. A separate deterministic test verifies returns through restarts, eviction, forgetting and expiry.

## Development

```powershell
ruff check .
ruff format --check .
python -m pytest -q
python scripts/smoke.py
```

Read the [architecture](docs/architecture.md), [research plan](docs/research_plan.md), [roadmap](docs/development_roadmap.md), [benchmark protocol and measurements](docs/benchmarking.md) and [contributor instructions](AGENTS.md). No project distribution license has been chosen yet.

## Endurance and resource limits

See the [six ten-minute trials](docs/endurance.md) and [local interactive report](runs/endurance25/report.html). The CPU runs missed the 200 ms delivery deadline on 16.93% of requests. Check delivery latency and target coverage alongside frame age.
