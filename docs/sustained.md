# Milestone 20 — Sustained real-time performance and memory lifecycle

## Run the study

From the repository root with the project environment, local DAVIS data, installed SSDLite weights and the Milestone 14 calibration artifact, choose a fresh ignored directory.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/sustained.py runs/sustained-repeat --device cuda --seconds 60 --pairs 2
& $py scripts/lifecycle.py runs/sustained-repeat
& $py scripts/sustained_report.py runs/sustained-repeat
```

Open `runs/sustained-repeat/report.html` locally. Use `--device cpu` for a separate CPU series. The lifecycle check alone needs only an existing empty output directory and the project's offline dependencies. The scripts use temporary SQLite files and local clips. The run directory retains metadata, traces, logs and reports. The manifest includes environment and input hashes. No webcam, personal database or remote service is involved.

## Paced protocol

Each trial starts a fresh process, loads one batch-one model, warms up on five blank frames and processes the same 854 by 480 MJPG file at 30 fps. The file cycles through bear, boat, horsejump-low and sheep. Each process starts from a copy of the same SQLite database containing 120 synthetic objects per class, with 16 one-hot views each. This is a stress workload. Seed objects are distractors and the cuts create artificial disappearances.

The resource policy uses asynchronous SSDLite, adaptive appearance, selective recovery and calibrated robust memory. The study shortens the near-match interval to two seconds, keeps a two-hour search horizon for the default series and caps storage at 512 objects and 8,192 events. For longer series the runner extends the horizon to cover setup and all pairs. A post-run check guards against aging out the seed. Production defaults stay unchanged.

Run scalar then cached and reverse the order for the next pair. Compare complete traces, including stale detector completions and any final drain. A late output exceeds 33.33 ms after decode. Drops count missing frames separately. Report end-to-end frame age, detector delivery and association independently. The [telemetry contract](architecture.md#memory-lifecycle-telemetry) explains timing boundaries and memory accounting. The interactive chart uses ten-second source windows with a shorter last window if needed.

These are unrendered, paced file runs. Camera buffering, display latency and very long sessions remain unmeasured. Asynchronous scheduling changes detector positions and work between trials. Counts of return events are diagnostics. They cannot establish accuracy without labeled correspondences.

## Controlled memory lifecycle

The CPU-only check uses a simulated clock across six file-backed sessions, 96 new objects in three classes, 32 object slots and 96 event slots. Each object receives three strong measurements and a weak final observation. Each return must use three supporting views and recover the original ID. The test checks eviction, cross-session retrieval, forgetting, fresh enrollment, foreign keys and expiry past the one-hour retention period. Both modes must emit identical event sequences and storage checkpoints.

The two paths agreed on 543 events, including 29 history returns. Forgetting reduced the object count from 32 to 31 and the view count from 96 to 93. Re-enrollment assigned a fresh ID. After advancing the clock by 3,601 seconds, all live rows and cached objects were gone. SQLite retained 108 KiB, including 18 free pages. The cache kept 135,936 bytes of allocated arrays with cleared descriptors. Neither storage figure measures process RSS.

## Local measurements

The local Windows 11 study used Python 3.13.2, Torch 2.6.0+cu126, Torchvision 0.21.0 and an RTX 500 Ada Laptop GPU with 4,094 MiB. Four 60-second CUDA FP32 processes each captured 1,800 frames. All drained successfully, with zero pending or rendered frames. Times below are milliseconds.

| Run | Inferred / passes | Drops | Late | Stale | Age p95 | Age p99 | Delivery p95 | Update p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scalar 1 | 337 / 421 | 2 | 24 | 1 | 18.49 | 39.00 | 175.42 | 32.36 |
| Cached 1 | 336 / 419 | 0 | 1 | 1 | 19.59 | 27.23 | 199.16 | 21.81 |
| Cached 2 | 338 / 422 | 1 | 5 | 1 | 18.81 | 26.58 | 190.68 | 21.75 |
| Scalar 2 | 314 / 386 | 3 | 21 | 3 | 21.80 | 40.81 | 230.91 | 35.57 |

| Run | Median CPU % | RSS median first / last 10 s, MiB | Sampled peak RSS, MiB | Final objects / events / views |
| --- | ---: | ---: | ---: | ---: |
| Scalar 1 | 83.1 | 1226.2 / 1228.0 | 1232.4 | 507 / 8102 / 7849 |
| Cached 1 | 81.1 | 1231.0 / 1233.0 | 1238.1 | 509 / 8107 / 7848 |
| Cached 2 | 83.8 | 1234.3 / 1237.9 | 1244.4 | 509 / 8111 / 7858 |
| Scalar 2 | 87.1 | 1225.7 / 1226.7 | 1233.2 | 506 / 8086 / 7819 |

Torch peak reserved memory was 60 MiB in every process. This excludes the CUDA context and other device allocations. The cached runs recorded 1,833 hits and 498 misses, then 1,831 hits and 500 misses. Each used 2,174,976 bytes for arrays. The final databases occupied 4.15 to 4.18 MiB. SQLite integrity and foreign-key checks passed.

Cached runs had lower p95 update time and fewer late frames in this series. The p95 frame age and detector delivery ranges overlapped. There were only two trials per mode, detector work varied, and local development activity including offline tests overlapped part of the series. These results cannot establish causality or long-term memory stability. Retrieval stays opt-in. The longer-run seed horizon guard was added after the series. The measured two-hour horizon and four-minute replay schedule are unchanged.
