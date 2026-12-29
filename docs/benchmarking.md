# Measuring the baseline

Use the [embedding protocol](embeddings.md) for descriptor quality, perturbation controls and detector coverage diagnostics.

The [gallery comparison](gallery.md) separates threshold selection from restart evaluation and compares two enrollment lengths on the same query windows.

The [scene memory evaluation](scene_memory.md) covers a scripted lifecycle, a natural detector replay and a one-hour simulated return gap.

The [motion study](motion.md) separates exact detection replay from asynchronous application performance.

For asynchronous detection, queue drops and full-timeline tracking at 30 and 60 FPS, see [paced replay](realtime.md).

The [signal comparison](robustness.md) includes per-model call matching, custom holdout details and the two-rate queue stress test.

For the gain predictor, the leave-one-clip-out regression check and three validation budgets, see [learned scheduling](learned_scheduling.md).

For annotated clips, paired comparisons, training data and the interactive report, follow the [natural-video protocol](scientific_evaluation.md).

See [temporal evaluation](temporal_evaluation.md) for tracking, scheduling, warmup and sustained measurements. The original measurements below used full inference without tracking.

Run from the checkout with the environment active. Save stdout JSON under ignored runs/. Also record git revision, source digest or camera settings, weight hash, command, package list, power mode and other workload. No randomized augmentation is used. Record seeds for future sampling. Keep raw footage private.

```powershell
python scripts/smoke.py --frames 120 --backend ssdlite --device cuda
python scripts/smoke.py --frames 120 --backend ssdlite --device cpu
perceptloop run --source webcam --headless --limit 120 --backend ssdlite
```

The smoke fixture generates 1280×720 MJPG with a moving rectangle at nominal 30 FPS and removes the temporary file. The default mock validates plumbing. Real detection on this clip measures a sparse workload. Neither establishes accuracy.

## Measurement boundaries

- Timer starts just before the capture thread, after model construction and source opening. Includes first inference, excludes teardown. Counts divided by elapsed seconds give average capture, fresh inference and render FPS. Captured frames include those evicted or still pending at early stop. Dropped counts application queue evictions only.
- Detector latency includes BGR conversion, transfers, network, postprocessing, CPU conversion and CUDA synchronization. End-to-end starts immediately after a successful read and ends after processing and optional GUI event handling. It includes queue wait and excludes sensor, decoder and physical display delay. Percentiles use the last 4096 processed frames at most. Dropped frames have no latency sample.
- Offline files block the producer and can show high queue latency. Paced playback schedules reads using nominal FPS and evicts old frames like a camera. Variable-rate timestamps are not reproduced. OpenCV may report a corrupt midstream file as EOF. Compare expected frame counts.
- GPU metrics cover PyTorch allocator memory only. Context, other processes and driver buffers are outside these numbers. Compare initial and final device to catch fallback.

## Real time with the default detector

One run per row on 25 December 2026, with the three-minute synthetic 1280 × 720 demo video (5,400 frames) paced at 30 FPS. Every run kept a database and wrote narration, except the one marked tracking only. Memory runs used `--keep-confidence 0.1`. Frame age runs from a successful read to the end of processing, over the last 4,096 processed frames.

| Device | Detector and policy | Processed | Dropped | Detector calls | Frame age p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| A100, 4 CPU cores | YOLOX-S, memory | 5,394 | 6 (0.1%) | 1,950 | 12.4 ms | 59 ms | 88 ms |
| A100, 4 CPU cores | YOLOX-S, every frame | 5,368 | 32 (0.6%) | 5,368 | 26.9 ms | 65 ms | 96 ms |
| 4 CPU cores | YOLOX-S, memory | 5,026 | 374 (6.9%) | 1,773 | 34.7 ms | 112 ms | 134 ms |
| 4 CPU cores | YOLOX-Tiny, memory | 5,106 | 294 (5.4%) | 1,676 | 36.7 ms | 103 ms | 118 ms |
| 8 CPU cores | YOLOX-S, memory | 4,800 | 600 (11.1%) | 1,768 | 39.1 ms | 113 ms | 145 ms |
| 8 CPU cores | YOLOX-S, every frame, tracking only | 4,214 | 1,186 (22.0%) | 4,214 | 65.1 ms | 136 ms | 151 ms |

The CPU is an AMD EPYC 9334. The six runs went at the same time on separate cores, so they shared memory bandwidth and cache. Eight cores did no better than four here, and the reason was not investigated. On a CPU, use the memory policy: detection on every frame does not keep up at 30 FPS. These figures say nothing about accuracy or about other hardware.

```bash
taskset -c 0-3 perceptloop benchmark --source scene.mp4 --paced --profile cpu --warmup 5 \
  --policy memory --keep-confidence 0.1 --db scene.sqlite --narrate events.txt
```

## Real time with larger models

One run per row on 25 December 2026 with release 0.4.0. Each run processed 1,800 frames of the same demo video paced at 30 FPS, with a database, narration, `--keep-confidence 0.1`, `--fixed-camera` and the default input size.

| Device | Detector and policy | Processed | Dropped | Detector calls | Frame age p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| A100, 8 CPU cores | YOLOX-S, memory | 1,800 | 0 | 660 | 6.8 ms | 39 ms | 55 ms |
| A100, 8 CPU cores | YOLOX-M, memory | 1,800 | 0 | 576 | 8.6 ms | 41 ms | 57 ms |
| A100, 8 CPU cores | YOLOX-L, memory | 1,800 | 0 | 276 | 8.7 ms | 46 ms | 52 ms |
| A100, 4 CPU cores | YOLOX-L, every frame | 1,800 | 0 | 1,800 | 24.5 ms | 31 ms | 34 ms |
| A100, 8 CPU cores | RF-DETR Medium, memory | 1,800 | 0 | 345 | 8.6 ms | 41 ms | 44 ms |
| A100, 4 CPU cores | RF-DETR Medium, every frame | 1,800 | 0 | 1,800 | 24.6 ms | 29 ms | 31 ms |
| 4 CPU cores | YOLOX-S, memory | 1,800 | 120 (6.3%) | 660 | 34.2 ms | 104 ms | 130 ms |
| 8 CPU cores | YOLOX-S, memory | 1,800 | 142 (7.3%) | 669 | 41.0 ms | 103 ms | 138 ms |
| 8 CPU cores | YOLOX-M, memory | 1,800 | 1,086 (37.6%) | 796 | 60.7 ms | 197 ms | 248 ms |
| 8 CPU cores | YOLOX-L, memory | 1,800 | 1,502 (45.5%) | 322 | 7.9 ms | 256 ms | 405 ms |
| 8 CPU cores | RF-DETR Medium, memory | 1,800 | 1,386 (43.5%) | 409 | 8.2 ms | 208 ms | 266 ms |

**On the A100, YOLOX-L and RF-DETR Medium keep up even when they run on every frame.** On the CPU, only YOLOX-S comes close. The memory policy called these two less often than YOLOX-S on this video, so their memory rows alone are an easier test. The RF-DETR rows for every frame and for the CPU used the evaluation version of the backend, which gives the same detections. The GPU runs went one at a time. The four YOLOX runs on the CPU went together on separate cores, and so did RF-DETR Medium and Large. GPU memory in use stayed below 1 GB for every model, but no smaller GPU was tested.

## Real time with release 0.8.0

One run per row on 26 December 2026 with the same demo video paced at 30 FPS, a database, narration and `--keep-confidence 0.1`. Since this release, PerceptLoop [estimates the camera motion](architecture.md#camera-motion) on every frame.

| Device | Detector and policy | Processed | Dropped | Detector calls | Frame age p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| A100, 4 CPU cores | YOLOX-S, memory | 5,400 | 0 | 1,878 | 13.6 ms | 38 ms | 44 ms |
| A100, 10 CPU cores | RF-DETR Medium, memory | 5,400 | 0 | 1,072 | 13.6 ms | 45 ms | 52 ms |
| A100, 4 CPU cores | RF-DETR Medium, every frame | 1,800 | 0 | 1,800 | 24.5 ms | 30 ms | 36 ms |
| 4 CPU cores | YOLOX-S, memory | 4,822 | 578 (10.7%) | 1,656 | 43.1 ms | 119 ms | 157 ms |

**The A100 still keeps up. On the CPU, more frames are dropped than in the first table**, which had 6.9% for the same setup. The runs were made on different days, and the CPU run shared the machine with other jobs. A [direct comparison](indoor.md#places-corrected-for-camera-motion) with 0.7.1 on 4 cores found a smaller difference, 5% against 4%. If the camera does not move, `--fixed-camera` turns the estimate off.

## Real time with release 0.8.1

Two changes in 0.8.1 shorten the delay without changing any result: [one OpenCV thread and no waiting for the disk](architecture.md#threads-and-disk-writes). The full demo video under the conditions of the previous section, one run per row:

| Device | Detector and policy | Dropped, 0.8.0 | 0.8.1 | Frame age p50 / p95 / p99, 0.8.0 | 0.8.1 |
|---|---|---|---|---|---|
| A100, 4 CPU cores | YOLOX-S, memory | 0 | 0 | 13.6 / 38 / 44 ms | 13.2 / 22 / 24 ms |
| 4 CPU cores | YOLOX-S, memory | 578 (10.7%) | 226 (4.2%) | 43.1 / 119 / 157 ms | 24.6 / 96 / 130 ms |

Both versions in alternation on the same cores, 300 frames per run at 30 FPS, three runs per version and video on the CPU and two on the A100, mean values. The two real videos come from the indoor set with a moving camera.

| Device | Video | Dropped, 0.8.0 | 0.8.1 | Frame age p95, 0.8.0 | 0.8.1 |
|---|---|---|---|---|---|
| 4 CPU cores, YOLOX-S | Demo scene | 5.7% | 0.0% | 95 ms | 51 ms |
| | video_10026 | 14.3% | 6.1% | 127 ms | 106 ms |
| | video_10687 | 40.7% | 29.5% | 167 ms | 132 ms |
| 8 CPU cores, YOLOX-S | Demo scene | 1.2% | 0.0% | 90 ms | 33 ms |
| | video_10026 | 8.2% | 2.0% | 106 ms | 93 ms |
| | video_10687 | 27.7% | 14.7% | 139 ms | 121 ms |
| A100, 8 CPU cores, RF-DETR Medium | Demo scene | 0.0% | 0.0% | 40 ms | 29 ms |
| | video_10026 | 0.0% | 0.0% | 40 ms | 27 ms |
| | video_10687 | 0.0% | 0.0% | 42 ms | 24 ms |

Several runs went at the same time on separate cores and shared one disk. **A video with much motion still overloads the CPU**, because the memory policy then runs the detector on most frames. Only this AMD EPYC 9334 server with an NVMe disk was measured. A slower disk should gain more from the second change.

## Real time with release 0.8.2

Release 0.8.2 also [compares looks](architecture.md#looks-in-the-tracker) in the tracker. That does not change the speed clearly. The full demo video under the conditions of the previous sections, one run per row:

| Device | Version | Detector and policy | Dropped of 5,400 | Frame age p50 / p95 / p99 |
|---|---|---|---|---|
| 4 CPU cores | 0.8.1 | YOLOX-S, memory | 297 (5.5%) | 24.1 / 94 / 159 ms |
| 4 CPU cores | 0.8.2 | YOLOX-S, memory | 187 (3.5%) | 24.3 / 92 / 118 ms |
| A100, 4 CPU cores | 0.8.2 | YOLOX-S, memory | 0 | 13.0 / 22 / 24 ms |
| A100, 10 CPU cores | 0.8.2 | RF-DETR Medium, memory | 0 | 13.1 / 26 / 32 ms |

The three YOLOX-S runs went at the same time on separate cores. A repeated run on the CPU varies by about two points: in the previous section, 0.8.1 dropped 4.2%.

Both versions in alternation on the same 4 CPU cores, 300 frames per run, three runs per version and video, mean values with YOLOX-S:

| Video | Dropped, 0.8.1 | 0.8.2 | Frame age p95, 0.8.1 | 0.8.2 |
|---|---|---|---|---|
| Demo scene | 0.1% | 2.4% (runs from 0% to 7%) | 51 ms | 61 ms |
| video_10026 | 6.6% | 6.9% | 106 ms | 108 ms |
| video_10687 | 31.6% | 30.9% | 144 ms | 143 ms |

With RF-DETR Medium on the A100 and 8 CPU cores, both versions dropped less than 2% of the same videos, and the 95th percentiles differ by at most 1 ms. These short runs have no warmup, and most of the drops probably come from the slow first detector call.

## Real time on a laptop

Release 0.8.2 on a Windows 11 laptop on 27 December 2026: Intel Core Ultra 7 165H (16 cores), 64 GB of memory, NVIDIA RTX 500 Ada Generation Laptop GPU with 4 GB, driver 597.34, plugged in. The options are those of the previous section. The runs came one after the other, and other programs used 8% to 13% of the CPU just before them.

| Device | Detector | Dropped of 5,400 | Frame age p50 / p95 / p99 | Detector time p50 / p95 |
|---|---|---|---|---|
| CPU, first run | YOLOX-S | 147 (2.7%) | 33.3 / 88 / 116 ms | 40 / 47 ms |
| CPU, second run | YOLOX-S | 127 (2.4%) | 30.7 / 88 / 114 ms | 38 / 44 ms |
| RTX 500 Ada | YOLOX-S | 40 (0.7%) | 36.7 / 73 / 97 ms | 55 / 63 ms |
| RTX 500 Ada | RF-DETR Medium | 289 (5.4%) | 9.5 / 100 / 136 ms | 37 / 120 ms |

- **Both detectors fit in 4 GB.** `nvidia-smi` showed 211 MiB of GPU memory in use with YOLOX-S and 603 MiB with RF-DETR Medium.
- **RF-DETR keeps up less well than on the A100**, where it dropped no frame. Its median frame age is low because most frames skip the detector.
- **The laptop did not get slower as it warmed up.** On the CPU, the third minute had the most drops, but it is also the hardest minute on the server.
- **This is one powerful laptop**, with one or two runs per row. Smaller laptops, laptops on battery and macOS have not been measured.
- The laptop played the 10 MB copy of the demo video from the project website, not the 97 MB original of the previous sections. With that copy, 4 cores of the AMD EPYC 9334 dropped 143 frames (2.6%).

**The laptop GPU lowers its clock between detector calls.** This is the likely reason why YOLOX-S takes longer per call on the GPU than on the CPU. A separate test of about a minute called each detector in blocks of four seconds, without pauses or once every 100 ms, and read the clock with `nvidia-smi`. Each cell has two blocks, median values:

| Detector | Calls | GPU clock | Network | Whole detector call |
|---|---|---|---|---|
| YOLOX-S | without pauses | 2190, 2175 MHz | 6.8, 6.9 ms | 12.8, 12.8 ms |
| YOLOX-S | every 100 ms | 615, 885 MHz | 16.4, 12.4 ms | 22.7, 18.7 ms |
| RF-DETR Medium | without pauses | 2512, 2475 MHz | 24.3, 24.6 ms | 39.2, 40.5 ms |
| RF-DETR Medium | every 100 ms | 1568, 1560 MHz | 29.8, 30.0 ms | 37.3, 37.5 ms |

During the pauses, the driver gave an idle GPU as the reason for the lower clock. YOLOX-S gives the GPU less work, so its clock falls further. Extra small tasks during the pauses did not help: the clock fell to 375 MHz and YOLOX-S took 36 ms. Two points stay open. The clock was not recorded in the paced runs of the first table, where YOLOX-S took 55 ms. And the first YOLOX-S block with pauses, before `nvidia-smi` read the clock, took only 13.5 ms, perhaps because the clock was still high after loading. Whether the power setting of the NVIDIA driver helps has not been tested. On the A100, the clock stayed at 1410 MHz with and without pauses.

To measure another computer, download [`laptop_test.py`](../scripts/laptop_test.py) and run it with Python. It installs the release in its own folder, plays the demo video for three minutes per detector and writes one JSON file. It never opens the webcam and sends nothing. Add `--gpu` for an NVIDIA GPU. The results above are in `runs/laptop-20261227/`, which is not in the repository.

## Local observations on 13 December 2026

One short run per row on the [local profile](hardware_profiles.md), SSDLite COCO_V1 FP32, 320 input, threshold 0.4, queue 2. Latencies are milliseconds.

| Headless source | Capture FPS | Inference FPS | Inference p50 / p95 | End-to-end p50 / p95 / p99 | Dropped |
|---|---:|---:|---:|---:|---:|
| Synthetic offline CUDA | 21.95 | 21.95 | 41.98 / 51.70 | 165.56 / 194.61 / 509.72 | 0 |
| Synthetic offline CPU | 13.00 | 13.00 | 77.26 / 81.34 | 306.16 / 316.90 / 321.50 | 0 |
| Webcam CUDA | 28.15 | 21.52 | 37.89 / 49.56 | 77.37 / 117.82 / 133.60 | 35 |

Both offline runs processed 120 of 120 with zero detected objects. Live capture counted 157 frames, 120 processed and two pending at shutdown. Both 720p CUDA runs peaked at 44.99 MiB allocated and 60 MiB reserved. Separately, a paced display check using 45 frames of a repeated resized public dog image at 640×480 and 15 FPS rendered 40 frames and evicted five.

These measurements include startup effects. Do not use them to certify sustained FPS, memory stability or quality. Next separate cold start from warm steady state, repeat with representative labeled scenes, vary buffer depth and measure CPU RSS, device-wide usage and energy where available. Compare policies on the same source timeline and account for drops, missed events and refresh deadlines.

## Adaptive deep memory

Follow the [restart and paced replay protocol](adaptive.md). Use a fresh output directory and report covered pairs, correct links, false merges, frame latency and detector delivery separately. Cached feature trials measure recognition only.

## Confidence calibration

Use the [split, reproduction commands and measurements](confidence.md). Freeze counts from the fitting split before computing evaluation metrics. Report pair-weighted calibration diagnostics separately from covered restart outcomes. Include uncovered pairs and compare both color and uncalibrated adaptive baselines on identical inputs.

## Coverage recovery

Use the [paired coverage audit](coverage.md) with the frozen confidence panel. Verify the 54 previous trial outcomes before comparing modes. Count shared windows separately from ordered pairs. Report same-object coverage, different-object coverage, returns, false links and lost coverage. Compare detector passes and asynchronous delivery under paced replay separately from offline service time.

## Selective recovery

Run the [three-mode comparison](selective.md) with the frozen calibration and restart panel. Count all replayed requests including repeated queries when estimating extra detector work. Separate reconstructed offline costs from measured paced delivery. Compare both prior modes with Milestone 15 and report per-pair coverage changes, accepted returns and false links.

## Compute-matched crop selection

Follow the [crop study protocol](crop_selection.md). Compare equal full-frame and supplemental pass counts in each independent window. Lock the heuristic request indices for center and learned placement. Compare periodic center placement at the same per-window count. Report measured detector costs separately because matching calls cannot guarantee identical time. Keep closed-loop and paced trials outside the matched comparison.

## Identity recovery

Use the [locked identity replay](identity.md) to compare identical detections with and without historical support. Verify every baseline pair against the prior heuristic run. Report changed links, covered positives, covered negatives and uncovered pairs separately. Treat first-query diagnostics as evidence of potential obstacles. Benchmark CPU association separately from detector throughput.

## Visual memory retrieval

Follow the [retrieval protocol](retrieval.md). Compare both paths to frozen robust outputs before interpreting cost. Rotate scalar, cold and preloaded modes against identical SQLite backups. Keep misses, single returns and competing matches separate. Report median and p95 update time, history reads and allocated array bytes. Record trial counts and distinguish synthetic CPU measurements from live pipeline latency.

## Sustained real-time replay

Use the [paced lifecycle study](sustained.md). Alternate order across pairs, start each process from the same SQLite seed and video, and check captured, processed, dropped, inferred, skipped, accepted, stale and drained counts. Audit all frame indices and completions, including the final drain. Compare 10-second source windows with full traces. Preserve missing samples as null. Report allocator peaks alongside RSS, row counts, free pages and cache hits. Keep simulated time separate from elapsed runtime. Test exact identity parity under deterministic arrivals independently of asynchronous timing.

## Deadline-aware inference

Use the [paired deadline protocol](deadline.md). Fix the deadline, compute targets, video and seed database across both modes. Reverse order between pairs. Report delivered and stale results, actual passes, crop vetoes and detector time alongside late outputs, annotated coverage and repeat identity support. Reconcile stage times per completion and include the drain. Keep the replay of logged baseline requests separate from closed-loop results. An avoided late crop cannot establish how the primary alone would have performed.

## Event-driven delivery

Use the [paired delivery protocol](delivery.md). Both modes use the same deadline-aware policy and worker warmup. Compare stage times, the first corrected output, frame age, total process CPU time and successful event waits per second. Check applied timestamps only for accepted results and output timestamps only for accepted results with a subsequent frame. Require exactly one completion per submission, no pending frames after EOF and no more successful event waits than captured frames plus submitted jobs plus a terminal signal. Compare actual detector work, drops, stale results and annotated targets under the same scheduling budget.

## Identity fragmentation and permanence

Follow the [permanence protocol](permanence.md). Require exact control parity with the frozen robust restart study, then compare the same reference/query windows at a simulated one-hour gap. Report correct links, false links and lost coverage on the same pair list, including which controls become uncovered. For paced clips, keep event delivery enabled in both modes. Report per-appearance IDs, supported and unsupported repeats, linked coverage, time spent waiting for assignment, stale results and first corrected output latency. A high count of reused IDs alone cannot establish identity correctness.

## Independent identity validation

Use the [frozen validation protocol](independent.md). Keep the 12 evaluation sequences disjoint from tuning data. Check archived data, prior sequence IDs and policy hashes before predictions. Score every ordered same-class pair at all three fixed query lengths. Report unsupported returns and negatives, first and later false links, linked frame coverage and paired assignment delay. Never aggregate overlapping prefixes as independent evidence. Keep real detections separate from synthetic-confidence box tests. The default stays immediate for endurance testing.

## Endurance and resource limits

Follow the [six-run protocol](endurance.md). Use one immutable replay and seed, alternating device order across pairs. Require 18,000 captures per run and reconcile frame, request, drain and storage totals. Compare full-trace frame age and delivery p95 and p99 separately. Inspect ten-second windows, compare post-startup and final RSS and allocator levels, and report device-wide free memory separately. Record stale requests and target coverage even when frame age stays low.

## Release verification

Run the [clean installation protocol](release_verification.md) before relying on a packaged build. Check counters on generated inputs independently of detector timing. Keep real backend results separate from offline mock checks. The endurance profile needs the original calibration input and explicit device selection to match the study settings.
