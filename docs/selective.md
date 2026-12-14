# Milestone 16 · Selective recovery

**Use selective mode when you want to try recovery at a lower cost.** Leave recovery disabled by default. In this experiment the planner retained the center crop’s four additional covered trials with 64.9% fewer supplemental passes. The four gains all depended on one motorcycle reference, and no new correct returns were observed.

## Restart coverage and work

| Mode | Covered pairs | Correct returns | False links | Extra passes | Mean cost | Median | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full frame | 29 / 54 | 4 / 13 | 0 / 16 | 0 | 44.7 ms | 42.9 ms | 63.2 ms |
| Center | 33 / 54 | 4 / 14 | 0 / 19 | 858 | 88.0 ms | 84.4 ms | 122.3 ms |
| Selective | 33 / 54 | 4 / 14 | 0 / 19 | 301 | 62.9 ms | 51.1 ms | 108.2 ms |

The full and center arms reproduced all 54 corresponding prior trial outcomes. The final selective arm matched center coverage and link decisions pair by pair. Estimated mean detector work fell by 28.5% relative to center. Each mode used the same calibration file and two-hit tracking rule. The coverage denominator includes all pairs. Correct returns and false links use only covered positives and negatives respectively.

The planner spent 74 passes on initial probes, 72 on tentative tracks, 43 on missed tracks and 112 on local motion. The credit limit blocked 445 requests and 112 had no usable signal. No crop was attributed to a memory mismatch or high positional uncertainty in this offline replay. Synthetic regression tests exercise those paths.

## Regression found during development

The first selective run yielded three correct returns. In car-roundabout, a crop at reference frame 28 added a car touching the left image edge. This changed a competing object's stored appearance. The query's best color similarity remained 0.968, but the ambiguity check abstained. The revised mode rejects supplemental boxes within one pixel of the physical image boundary. This restored the fourth return without relaxing the identity thresholds. It can miss legitimate edge objects. The initial local results are in `runs/selective16` and the revised run is in `runs/selective16-interior`.

## Paced production replay

Each mode processed the same ten-second, 30 fps MJPG replay of rallye, libby, drift-chicane and mbike-trick twice, reversing order on the second pass. All used the asynchronous resource policy, five warmup calls, adaptive appearance, the same calibration file and the default 250 ms deadline. Counts and detector seconds are sums across both runs. Latencies are the means of run-level p95s.

| Mode | Inferred frames | Extra passes | Total passes | Detector seconds | Frame p95 | Delivery p95 |
|---|---:|---:|---:|---:|---:|---:|
| Full frame | 157 | 0 | 157 | 8.79 | 3.45 ms | 100.3 ms |
| Center | 96 | 96 | 192 | 10.36 | 2.66 ms | 149.0 ms |
| Selective | 146 | 38 | 184 | 9.01 | 3.37 ms | 133.9 ms |

All modes processed 600 frames each with zero drops and zero stale results. Selective scheduling ran primary inference on 50 more frames than center while using eight fewer total passes. Its 38 crops included 28 local motion responses, four tentative tracks, three missed tracks, two initial probes and one memory mismatch. One deadline check suppressed an extra pass. The remaining skips were 94 budget limits and 13 stable frames.

Headless frame output can use predictions before an inference result arrives. Delivery time measures input age when the main loop collects the worker result. These short timing trials do not measure identity accuracy during paced playback, isolate the effect of spatial placement or establish sustained performance.

## Using selective recovery

From the repository root in PowerShell, use the fitted [Milestone 14](confidence.md) calibration file for a temporary webcam session.

```powershell
.\.venv\Scripts\python.exe -m perceptloop run --source webcam --policy resource --async-inference --appearance adaptive --match-calibration runs/confidence14/calibration.json --selective-recovery
```

The planner also works without a calibration file. Selective mode activates tracking and memory. Persistence requires an explicit database. Use `--no-recovery` if an existing YAML profile enables center recovery. The [architecture](architecture.md#selective-recovery) details the priority order, resource checks and crop allowance.

## Reproduce the measurements

Use a fresh output directory, the local DAVIS data, the cached detector and the completed confidence study. Both measurement commands accept `--prior` for another confidence study directory. They inherit the device from that study.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/coverage_study.py runs/selective-repeat --selective
& $py scripts/coverage_paced.py runs/selective-repeat --selective
& $py scripts/selective_report.py runs/selective-repeat
```

The local setup used Windows 11, Python 3.13.2, Torch 2.6.0+cu126, Torchvision 0.21.0 and an RTX 500 Ada Laptop GPU with 4,094 MiB. All modes ran batch one in FP32 with a single SSDLite model. Peak PyTorch allocation in the paired full and center loop was 33.8 MiB.

## Protocol

The [Milestone 15 panel](coverage.md) contains 54 ordered restart pairs. The experiments share 654 distinct input frames. Each of 20 references is enrolled once. Each of 54 queries starts from a copy of the appropriate reference database, making 858 replayed requests in total. The planner starts fresh in each window and can spend two crops early. This increases the fraction of extra passes in short windows. The offline planner receives no simulated pressure or deadline. Tracking, memory and motion signals are causal. Annotations only determine evaluation outcomes.

Service cost estimates reuse the measured time for each full pass, adding either the measured center supplement or the selective planner and its optional crop. They include eager feature pooling and exclude tracking, memory updates, image decoding and database copying. Separate paced runs measure actual asynchronous execution with lazy pooling. The restart results come from reused sequences, and the edge rule was developed after inspecting a regression on this panel. Independent validation remains necessary.
