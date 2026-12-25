# Motion-compensated tracking · Milestone 9

Use the optional tracker with the existing [spline model](robustness.md) from PowerShell. Press Q or Esc to close. The default tracker remains unchanged.

```powershell
Set-Location -LiteralPath 'C:\Users\shote\Documents\PerceptLoop'
.\.venv\Scripts\perceptloop.exe run --source webcam --policy learned --value-model runs/robust7/spline.json --budget-hz 6 --async-inference --flow --warmup 5 --backend ssdlite
```

The [architecture notes](architecture.md) describe the optical flow, confidence gate and temporary occlusion handling. No extra runtime packages are required. Camera compensation models translation only. Large viewpoint changes, rotation, blur, hard cuts and unreliable foreground points can distort the estimates. Track confidence still comes from the detector.

## Matched detector comparison

Across 16 previously used DAVIS sequences, SSDLite320 FP32 ran on 263 of 1,033 frames at a normalized 24 FPS. Both trackers received the same cached detections every fourth frame. At zero delay the observation is available on its source frame. At two frames of delay it arrives 83.3 ms later, corrects the saved tracker and predicts forward. Earlier output stays unchanged. Measurements arriving after the final output cannot improve that sequence. These runs isolate the tracking changes from scheduling and use equal detector work. Optical flow adds CPU work.

| Measurement delay | Baseline HOTA | Flow HOTA | Paired change (95% interval, pp) | Baseline IDF1 | Flow IDF1 | Switches, baseline → flow |
|---|---:|---:|---:|---:|---:|---:|
| Immediate | 41.78% | 45.16% | +3.38 [+0.63, +6.30] | 54.98% | 57.88% | 13 → 10 |
| Two frames | 36.30% | 38.42% | +2.12 [−0.40, +4.47] | 49.44% | 50.84% | 11 → 9 |

TrackEval quality scores average clips equally. Switches are totals. The intervals use 10,000 paired whole-clip bootstrap samples. IDF1 intervals include zero for both delays. The delayed HOTA change ranges from −10.71 points on bmx-trees to +9.39 on dog. The delayed tracking p95 rose from 0.22 to 4.50 ms, excluding decoding and neural inference. The test combines optical flow with the association changes and cannot separate their contributions.

## Paced comparison

The second experiment used the [paced replay protocol](realtime.md) on Windows with the RTX 500 Ada 4 GB and the 6 Hz spline policy. Both modes ran asynchronously. Each mode ran once for 15 seconds per rate. Refresh decisions could vary. Both modes dropped zero frames.

| FPS | Tracker | Calls | On time | Frame p95 | HOTA | IDF1 |
|---|---|---:|---:|---:|---:|---:|
| 30 | Baseline | 90 | 450/450 | 2.04 ms | 28.05% | 36.65% |
| 30 | Flow | 90 | 450/450 | 6.57 ms | 27.55% | 37.12% |
| 60 | Baseline | 90 | 900/900 | 1.79 ms | 16.60% | 16.49% |
| 60 | Flow | 88 | 897/900 | 8.67 ms | 17.91% | 21.82% |

A late frame still contributes to full-timeline HOTA. The dashboard also reports on-time HOTA with late predictions removed. These short runs use headless playback and repeated footage. Physical camera and GUI latency remain unmeasured.

## Reproduce

Use the project detector and TrackEval environments, the local DAVIS data and the Milestone 7 study. Choose a new output directory.

```powershell
$python = '.\.venv\Scripts\python.exe'
$run = 'runs/motion-repeat'
$eval = '.\.venv-eval\Scripts\python.exe'
& $python scripts/motion_study.py $run --eval-python $eval
& $python scripts/realtime.py "$run/paced" --compare-flow --seconds 15 --eval-python $eval
& $python scripts/motion_report.py $run
Start-Process "$run/report.html"
```
