# Temporal baseline evaluation

## Controlled discovery challenge

Run from the checkout. The challenge itself only needs the core environment. Optional [TrackEval](https://github.com/JonathonLuiten/TrackEval) metrics run in a separate Python 3.13 environment because version 1.3.0 requires a newer NumPy than the detector. Choose a new output directory per run.

```powershell
.venv\Scripts\python scripts/compare.py --output runs/challenge
python -m venv .venv-eval
.venv-eval\Scripts\python -m pip install -r scripts/eval-requirements.txt
.venv-eval\Scripts\python scripts/evaluate.py runs/challenge
```

The pinned fixture in scripts/compare.py has 120 frames at 30 FPS, 320×180 MJPG. The first 48×40 white box moves two pixels per frame before stopping at frame 60. A stationary 16×16 box appears at frame 76. The targets occupy separate lanes and never cross. No randomness is used. A threshold and contour detector isolates scheduling and tracking behavior from neural network errors. The test counts confirmed and tentative outputs, including predictions. Discovery requires an observed box at IoU ≥ 0.5. The adapter sends one contiguous single-class sequence to TrackEval with xyxy IoUs, default HOTA thresholds and 0.5 for identity and CLEAR. It does not implement MOTChallenge ignore-region or class preprocessing.

| Policy | Detector calls | HOTA | IDF1 | ID switches | Small-object discovery delay |
|---|---:|---:|---:|---:|---:|
| Full | 120 | 0.9819 | 1.0000 | 0 | 0 frames |
| Fixed every 5 | 24 | 0.9262 | 0.9877 | 0 | 4 frames (133 ms) |
| Fixed every 9 | 14 | 0.8875 | 0.9845 | 0 | 5 frames (167 ms) |
| Motion | 14 | 0.8320 | 0.9464 | 0 | 11 frames (367 ms) |
| Memory | 24 | 0.9167 | 0.9695 | 0 | 0 frames |

At equal detector counts, fixed-9 located the small entrant six frames earlier than motion. Motion used one initial detection, nine motion triggers and four deadline refreshes. The new box occupies under 0.5% of the image, below the 2% global motion trigger. A forced refresh recovered it. This fixture intentionally exposes the weakness of a global threshold. Results do not establish superiority on natural video. Equal call counts do not guarantee equal wall time, power or accuracy.

## Runtime accounting

- The limit counts processed frames. On a completed run, captured = dropped + pending + processed and processed = inferred + skipped. Frame eviction happens before scheduling. Detector skip fraction is a call count statistic.
- Warmup runs the requested number of unmeasured detector calls on black frames at the configured camera dimensions before opening the source. It never advances the tracker. GPU allocator peaks include initialization and warmup. File resolution may differ from warmup resolution.
- Output reports inference percentiles for the last 4096 calls and end-to-end percentiles for the last 4096 processed frames. For skips the trace records null inference_ms and detections. Zero detections means the detector actually ran. Track boxes include filtered observations and extrapolations. Trace writes are excluded from that frame's latency and included in throughput.
- Process RSS is sampled at measurement boundaries and about once per second. NVML reports device-wide utilization for physical GPU 0 when available, including other work. This assumes the local single GPU setup. Unavailable readings remain null. Sampled peaks can miss short spikes. Keep optional JSONL output on local disk with adequate free space. Memory use is bounded but trace file size grows with duration and track count.
- For paced files compare the same source timeline and report drops. For offline policy comparison use identical files without drops. Do not compare inference FPS alone when one policy skips calls.

## Sustained measurement protocol

```powershell
.venv\Scripts\python scripts/soak.py runs/soak-v2
```

A fresh process runs each of three CUDA and three CPU trials sequentially. Each uses ten warmup calls, a paced 6000-frame synthetic 720p MJPG clip at 10 FPS, FP32 SSDLite320, tracking enabled, full inference and a two-frame queue. The moving rectangle is a sparse workload. Runs sample the detector allocator and host RSS. Each JSON summary compares medians of the first and last 60 periodic samples and recomputes latency percentiles over the complete trace. A rise in sampled RSS alone does not demonstrate a leak. Inspect the trend after the bounded 4096-sample windows fill. A separate local folder and --seconds 10 --repeats 1 --devices cpu provide a short functional check.

## Local results, 13 December 2026

On the [Windows laptop](hardware_profiles.md), all six runs lasted at least 600 seconds. The table uses complete traces, including only frames processed. The first CUDA run overlapped setup of the separate evaluation environment and test execution. Other system load was uncontrolled.

| Device and trial | Drops / 6000 | End-to-end p95 (ms) | p99 (ms) | Initial → final median RSS (MiB) | Mean device utilization |
|---|---:|---:|---:|---:|---:|
| CUDA 0 | 0 | 81.58 | 90.02 | 1045.41 → 1047.07 | 34.22% |
| CUDA 1 | 0 | 75.95 | 82.11 | 1041.71 → 1033.09 | 33.85% |
| CUDA 2 | 0 | 77.38 | 85.02 | 1036.89 → 1038.28 | 34.06% |
| CPU 0 | 0 | 82.88 | 88.09 | 629.30 → 630.15 | — |
| CPU 1 | 0 | 85.39 | 95.12 | 629.42 → 630.20 | — |
| CPU 2 | 1 | 83.14 | 92.69 | 629.15 → 629.95 | — |

All periodic CUDA samples showed 13.34 MiB allocated and 60 MiB reserved by PyTorch. CPU RSS rose 0.78–0.85 MiB, with minute medians flat over the final two minutes in all three trials. CUDA RSS varied in both directions. These observations show no consistent late growth in this sparse workload. They cannot rule out leaks with dense tracking or longer streams. CPU trial 2 evicted source index 1434 during a slowdown. Frame 1432 took 197.8 ms for inference and frame 1433 reached 307.6 ms end-to-end. The trace does not identify the cause.

An independent offline integration check replayed the same 45-frame, 15 FPS, 640×480 repeated [dog image](hardware_profiles.md) clip under CUDA FP32 with five warmups and tracking enabled. Full, fixed-5 and motion made 45, 9 and 6 calls respectively. Each processed all frames and created two track IDs. Motion used only the initial trigger and five refreshes. The 500 ms refresh fell between frames, so the first eligible frame was at 533 ms. This static clip has no annotated identities and provides no accuracy estimate.
