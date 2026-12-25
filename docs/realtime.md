# Milestone 8 · Asynchronous inference

The detector can now run while the caller predicts tracks and draws frames. Use the existing [spline predictor](robustness.md) from PowerShell. Press Q or Esc to close. This command uses in-memory object history.

```powershell
Set-Location -LiteralPath 'C:\Users\shote\Documents\PerceptLoop'
.\.venv\Scripts\perceptloop.exe run --source webcam --policy learned --value-model runs/robust7/spline.json --budget-hz 6 --async-inference --deadline-ms 250 --warmup 5 --backend ssdlite
```

With a local video use `benchmark --paced` for headless measurements. The [worker contract](architecture.md) covers the single outstanding request, timestamp compensation, memory and shutdown. An inference call may take several frames to finish. Initial outputs have no tracks until the first accepted measurement. The full policy in asynchronous mode submits whenever available. Use synchronous mode to run detection on every processed frame.

## Repeat the comparison

Use the [Milestone 7 study](robustness.md), the same DAVIS input files and a new output directory. Both commands run locally.

```powershell
$python = '.\.venv\Scripts\python.exe'
$run = 'runs/realtime-repeat'
& $python scripts/realtime.py $run --previous runs/robust7 --eval-python .venv-eval\Scripts\python.exe --seconds 30
& $python scripts/realtime_report.py $run
Start-Process "$run/report.html"
```

The test used Windows, Python 3.13, an RTX 500 Ada 4 GB, SSDLite320 FP32, five warmup calls, a two-frame queue and a spline target of 6 Hz. Four DAVIS clips (bmx-trees, cat-girl, mallard-fly and sheep) repeat as one temporary 854×480 MJPG file per rate. Mask boxes are scaled to the replay size. Each segment receives distinct truth IDs. Tracking runs continuously across hard cuts and scoring filters to the segment's target class. Replaying the same image sequence faster changes apparent motion. Compare modes within a rate.

Each 30-second source ran once per mode, synchronous first at 30 FPS and asynchronous first at 60 FPS. The runs are headless. Frame latency starts when a decoded frame is ready and ends after the pipeline prepares output, before trace serialization. The deadline is one source interval (33.33 or 16.67 ms). Dropped frames have empty predictions. On-time HOTA additionally empties late predictions. Earlier frames are never rescored using later corrections. This is a custom tracking benchmark with repeated scenes and no statistical independence across repetitions.

| FPS | Mode | Calls | Dropped | On time | Frame p95 ms | HOTA % | On-time HOTA % | IDF1 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 30 | Sync | 176 | 0 | 707/900 | 55.21 | 26.98 | 21.13 | 37.23 |
| 30 | Async | 180 | 0 | 900/900 | 1.93 | 26.90 | 26.90 | 35.41 |
| 60 | Sync | 174 | 171 | 1282/1800 | 56.16 | 18.49 | 14.47 | 21.98 |
| 60 | Async | 180 | 0 | 1800/1800 | 1.77 | 17.26 | 17.26 | 17.29 |

Async measurement delivery p95 was 100.06 ms at 30 FPS and 83.77 ms at 60 FPS. All 360 results were accepted within the separate 250 ms freshness limit. Frame updates were faster because they could use prediction. The underlying detector still ran at roughly six calls per second. The synchronous path retained higher full-timeline HOTA and IDF1 at both rates. Call counts differed slightly. Keep asynchronous inference optional until repeated, independent runs and actual camera-to-display measurements establish the trade-off on live sources.
