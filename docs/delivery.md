# Milestone 22 — Event-driven inference and low-latency result delivery

## Enable it locally

From the repository root with the project environment and local SSDLite weights, run the following command for a local video. Choose an existing file for the source. The example uses temporary memory and no trace.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m perceptloop benchmark --source private/scene.avi --paced --warmup 5 --policy resource --async-inference --selective-recovery --robust-memory --long-reid-hours 2 --fast-retrieval --deadline-aware --deadline-ms 200 --event-driven --backend ssdlite
```

Use `--no-event-driven` or omit the flag for frame polling. YAML profiles can set `event_driven: true` together with `async_inference: true`. The policy works independently of crop selection and memory settings. See the [event and trace contract](architecture.md#event-driven-delivery).

## Reproduce the comparison

Use the [Milestone 21 prerequisites](deadline.md) including the local DAVIS data and saved calibration. Choose a new output directory.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/sustained.py runs/delivery-repeat --event-study --deadline-study 200 --seconds 75 --pairs 2
& $py scripts/deadline_report.py runs/delivery-repeat
```

Open `runs/delivery-repeat/report.html` locally. The directory also contains `summary.json`, a manifest, per-run logs, traces and annotated targets. The encoded video and SQLite copies are temporary. Each process starts with the same 480-object seed and five warmup calls on the detector worker. Both modes use adaptive appearance, calibrated robust memory, cached retrieval, selective recovery and the same 200 ms deadline with resource scheduling at 10 Hz and 600 detector ms per source second. The scheduled work can change because earlier collection changes the measured cost of waiting and when measurements become available. Inspect actual passes and detector time alongside responsiveness.

The runner alternates order across pairs. The report checks source-frame order, submission and completion correspondence, crop decisions using only earlier measurements, timing order, wakeup accounting and the memory limits. The experiment keeps a single model resident, with batch one. It is headless. Frame timing starts at decoded readiness and excludes camera buffering and display latency.

## Reading the metrics

- Collection measures the wait from the end of inference to the main thread receiving the result. Delivery starts at the submitted frame's readiness and includes collection. Both include stale results.
- Application measures through the tracker and memory correction. First output measures through the first processed frame that can use the correction. These exclude stale results. A drained measurement has no output. Faster collection can leave output latency unchanged while waiting for the next frame.
- The process CPU percentage uses total process CPU time divided by measured wall time. One fully occupied logical core is 100%. Successful event waits include capture signals, detector notifications and EOF. Signals can coalesce. Frame polling waits on the existing queue and has no event-wait count.
- Coverage uses one annotated target per visible frame, matching class and box IoU of at least 0.5. Timely coverage also requires output within one frame interval after decode. Dropped targets count as misses. Repeated-clip ID agreement uses the [same majority and support rules](deadline.md#scoring-and-checks) as Milestone 21. There are no same-class negative controls.

## Local measurements

The final series used Windows 11, Python 3.13.2, Torch 2.6.0+cu126, Torchvision 0.21.0 and an RTX 500 Ada Laptop GPU with 4,094 MiB. Four fresh CUDA FP32 processes each captured 2,250 frames at 30 fps. The video and DAVIS input hashes matched Milestone 21. The recorded source and calibration hashes verified. Both modes used the same five worker warmups and the same configured compute budget. Actual detector work differed slightly.

All timing columns below are per-trial p95 in milliseconds. Frame age starts at readiness of the current output frame. The first corrected output is measured from the older detector input that supplied its correction.

| Run | Collection | Delivery | Application | First corrected output | Frame age | Process CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Poll 1 | 31.761 | 171.31 | 185.79 | 190.39 | 17.20 | 84.18% |
| Event 1 | 0.184 | 146.79 | 163.11 | 175.61 | 9.24 | 87.18% |
| Event 2 | 0.180 | 148.45 | 167.48 | 176.09 | 8.83 | 83.82% |
| Poll 2 | 35.561 | 171.71 | 190.97 | 195.56 | 17.65 | 82.35% |

| Run | Requests | Passes | Detector seconds | Stale | Drops | Late frames | Covered | Timely | Repeated ID / supported |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Poll 1 | 458 | 574 | 39.5 | 2 | 0 | 0 | 1,910 | 1,910 | 14 / 27 |
| Event 1 | 464 | 581 | 39.6 | 0 | 0 | 0 | 1,927 | 1,927 | 14 / 27 |
| Event 2 | 456 | 571 | 39.4 | 0 | 1 | 1 | 1,910 | 1,909 | 14 / 27 |
| Poll 2 | 460 | 576 | 39.5 | 2 | 3 | 7 | 1,891 | 1,884 | 15 / 27 |

The event loop collected 916 of 920 measurements between frames. It woke 2,700 and 2,693 times, about 36 times per second including capture notifications. Process CPU rose by 3.01 and 1.47 percentage points. The first corrected output arrived 14.78 and 19.46 ms sooner at p95. The frame cadence still limits when a correction becomes visible.

Each trial had 28 repeat pairs with one unsupported sheep pair. The event mode retained the majority ID on every bear and boat repeat and on none of the supported horse and sheep repeats. Coverage differences are descriptive. Two pairs on repeated footage do not establish a general accuracy benefit, a hardware-independent CPU budget or a live camera latency guarantee. Keep event delivery opt-in.
