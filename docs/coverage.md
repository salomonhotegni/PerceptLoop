# Milestone 15 · Detection and tracking coverage recovery

**Leave recovery off for routine use.** A second square view recovered one motorcycle reference, making four additional pairs evaluable. The count of correct returns stayed at four. Median detector time nearly doubled.

## Where coverage was lost

The audit reproduced the [Milestone 14](confidence.md) calibrated baseline on all 54 ordered trials. Each trial needs both a reference and a query. There are 20 unique clips and 40 distinct clip windows. The same window participates in multiple pairs.

For each frame the audit records the furthest stage reached by the annotated target. The window takes the best stage across frames. The stages are target annotated, requested class detected, measurement IoU at least 0.5, track confirmed, and track linked to memory. Predictions cannot satisfy coverage. A link to a newly assigned object counts as coverage. Correct return requires the original object ID.

| Baseline reference | Baseline query | Uncovered pairs |
|---|---|---:|
| Missing class | Covered | 8 |
| Covered | Missing class | 7 |
| Missing class | Missing class | 3 |
| Covered | Target absent from annotations | 5 |
| Missing class | Target absent from annotations | 2 |

Seven pairs involve a query with no target annotation, in bmx-bumps or night-race. The other 18 lack a same-class detection on at least one side. At the baseline 0.40 detector cutoff, no uncovered pair failed solely at track confirmation or memory association. This is why the implementation keeps the two-hit rule and existing identity thresholds.

## Paired replay

The optional crop centers a square on the full frame. It reuses SSDLite sequentially with the same cutoff. The [runtime contract](architecture.md#coverage-recovery) describes deduplication, pressure gates and counting. The offline study paired each full pass with a crop on all 654 frames. It used the same full detections in both arms, eagerly extracted features for replay, and retained the previous calibration file, simulated one-hour gap, enrollment and query windows. Annotations were used only to score outputs.

| Mode | Covered positives | Covered negatives | Correct returns | False links | Detector median / p95 |
|---|---:|---:|---:|---:|---:|
| Full | 13 / 20 | 16 / 34 | 4 / 13 | 0 / 16 | 66.9 / 87.9 ms |
| Full plus crop | 14 / 20 | 19 / 34 | 4 / 14 | 0 / 19 | 131.9 / 174.0 ms |

The mbike-trick reference became usable for its own query and three different motorcycles. Its own query received a different identity. No covered pair was lost. The night-race reference reached the requested class but missed the overlap cutoff. The drift-chicane reference and libby query reached the overlap cutoff but lacked confirmed matches. Four windows still lacked the class entirely. Two had no annotation. The car-shadow to car-roundabout false link remained blocked.

The four newly covered trials share one reference. This exploratory result on reused clips cannot establish a general gain or a false-positive rate for unannotated detections. Crops can introduce spurious boxes and miss off-center targets.

## Paced playback

A separate production run used lazy adaptive features, the resource scheduler and asynchronous inference on a 30 fps MJPG replay of rallye, libby, drift-chicane and mbike-trick. Two ten-second runs per mode used reversed order on the second pass. Five warmup calls preceded each run. Counts are sums and latency columns average per-run p95 values.

| Mode | Processed | Inferred frames | Detector passes | Frame p95 | Delivery p95 |
|---|---:|---:|---:|---:|---:|
| Full | 600 | 132 | 132 | 3.71 ms | 121.7 ms |
| Full plus crop | 600 | 77 | 154 | 3.55 ms | 175.0 ms |

All four runs had zero drops and zero stale results. Headless output can use predictions while detector work remains pending. Delivery p95 measures the age of an input when the result reaches the main loop. This timing study does not score live identities or establish sustained performance.

## Reproduction

The local study used Windows 11, Python 3.13.2, Torch 2.6.0+cu126, Torchvision 0.21.0, FP32 batch one and an RTX 500 Ada Laptop GPU with 4,094 MiB. Peak PyTorch allocation in the offline detector loop was 33.8 MiB. Use the existing DAVIS data, cached checkpoint and completed confidence study. Choose a fresh directory. Both measurement scripts accept `--prior` to locate a different confidence run and inherit its device.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/coverage_study.py runs/coverage-repeat
& $py scripts/coverage_paced.py runs/coverage-repeat
& $py scripts/coverage_report.py runs/coverage-repeat
```

To try temporary memory with the locally fitted calibration file, run from the project directory.

```powershell
.\.venv\Scripts\python.exe -m perceptloop run --source webcam --policy resource --async-inference --appearance adaptive --match-calibration runs/confidence14/calibration.json --recovery
```

Use `--no-recovery` to override a YAML setting. The default remains disabled. No camera or persistent personal database was used in this experiment.
