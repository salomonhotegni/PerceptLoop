# Milestone 21 — Deadline-aware inference

## Enable the experimental policy

Use a local video from the project directory. This example requires installed SSDLite weights and the calibration artifact. The database is temporary. Omit the trace option for a summary only.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m perceptloop benchmark --source private/scene.avi --paced --warmup 5 --policy resource --async-inference --selective-recovery --appearance adaptive --match-calibration runs/confidence14/calibration.json --robust-memory --long-reid-hours 2 --fast-retrieval --deadline-aware --deadline-ms 200 --trace runs/scene-deadline.jsonl
```

Choose a fresh trace path with an existing parent directory. Use `--no-deadline-aware` for the baseline. Both modes default to 250 ms. A smaller value tightens the acceptance window and may reject useful updates. The [architecture](architecture.md#deadline-aware-asynchronous-inference) covers warmup, admission, crop estimates and stale completions.

## Reproduce the comparison

Use the [Milestone 20 setup](sustained.md) and a fresh destination.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/sustained.py runs/deadline-repeat --deadline-study 200 --seconds 75 --pairs 2
& $py scripts/deadline_report.py runs/deadline-repeat
```

Open `runs/deadline-repeat/report.html` locally. The manifest records the environment and hashes. The output also includes per-frame traces, annotated targets, per-run summaries and the combined `summary.json`. All files stay local. The study uses no webcam or personal database.

The study uses identical 30 fps video, four DAVIS classes, 480 synthetic distractors and a fresh SQLite copy for every process. Both modes use cached retrieval, the asynchronous resource policy, 10 Hz and 600 detector ms per source second as scheduling targets, plus five blank warmup calls. The deadline is set to 200 ms to exercise the boundary at six frames. Run order is baseline, aware, aware, baseline. This compares the whole policy including its warmup placement. Detector work and collection times can vary. The experiment is headless and excludes camera and display delay.

## Scoring and checks

- Audit the full timeline, missing frames, submissions, completions, stale results and drain. Verify that every completed request's stage times sum to its delivery latency. A trace records both requested and executed work. A veto counts as one primary pass.
- Reconstruct each aware reserve from prior timings and the current primary duration. For each executed baseline crop, also compute the gate decision using that baseline's recorded history. Count the original timely and stale outcomes. Those decisions describe a fixed log. They cannot predict new arrival times or downstream tracking after a cancellation.
- Each clip contributes one annotated target per visible frame. Coverage requires a same-class output with box IoU at least 0.5. Timely coverage also requires frame age at most one frame interval. Prediction-only outputs can count. A missing output is uncovered. Linked matches require an object ID.
- For each consecutive repeat of a given class, compare the two majority object IDs. Each must have at least three votes and over half of that appearance's linked matches. Report unsupported pairs separately. There is only one repeated target per class, so this measures continuity and provides no same-class false-match controls. Clip repetition also limits generalization.
- Inspect the first delivery separately. In the pilot, warmup on the main thread left worker startup on the measured path. A six-frame source gap also sometimes exceeded 200 ms by floating-point error. The final protocol uses a one-nanosecond tolerance in both modes. The aware mode runs any requested warmup on its worker. Pilot trials are excluded from the final comparison.

## Measurements

The final series ran on Windows 11 with Python 3.13.2, Torch 2.6.0+cu126, Torchvision 0.21.0 and an RTX 500 Ada Laptop GPU (4,094 MiB). Each isolated CUDA FP32 process captured 2,250 frames, using batch one. All four passed the trace, timing, configuration and SQLite checks. The code and calibration hashes matched the final manifest. Times are milliseconds unless specified.

| Run | First delivery | Later delivery p95 | All delivery p95 | Frame age p95 | Inferred | Stale | Dropped | Crops | Vetoes | Detector seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 1 | 312.85 | 169.08 | 169.14 | 16.08 | 471 | 3 | 1 | 112 | 0 | 39.1 |
| Aware 1 | 178.85 | 169.86 | 169.96 | 17.10 | 459 | 0 | 1 | 116 | 1 | 39.3 |
| Aware 2 | 206.68 | 171.24 | 171.45 | 18.23 | 435 | 7 | 0 | 110 | 5 | 39.7 |
| Baseline 2 | 313.74 | 170.25 | 170.33 | 17.00 | 458 | 5 | 0 | 100 | 0 | 39.5 |

The first primary pass took 244 and 248 ms on baseline versus 152 and 186 ms on aware. Both aware runs vetoed the first crop. One first delivery met the 200 ms deadline. Later p95 excludes the first request. The policy did not reduce that metric in either pair. Collection alone took 32 to 36 ms at p95. Six later stale results in the second aware trial involved crops, five with delivery between 200 and 202 ms. Near a polling boundary small changes matter.

The baseline planner rejected 30 and 63 opportunities before crop selection. The aware planner checks cost later and ran 226 crops in total against 212 baseline crops. On the fixed baseline logs, the new gate would have canceled three stale requests and zero timely ones. Five stale requests would still have passed the gate. Two canceled requests already exceeded the deadline on their primary alone.

| Run | Covered / 2,250 | Timely / 2,250 | Linked frames | Repeated ID / supported pairs | Unsupported pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline 1 | 1,900 | 1,896 | 1,724 | 15 / 27 | 1 |
| Aware 1 | 1,924 | 1,919 | 1,768 | 14 / 28 | 0 |
| Aware 2 | 1,895 | 1,890 | 1,721 | 14 / 28 | 0 |
| Baseline 2 | 1,875 | 1,874 | 1,714 | 14 / 27 | 1 |

Both aware trials kept the same majority ID for all bear and boat repeats and none of the horse and sheep repeats. No mode changed ID between linked matches within a clip. These repeated scenes and two trials per mode cannot establish a general coverage or identity improvement. Keep the policy experimental. Further work should test whether polling earlier helps near-deadline crops without increasing frame age, CPU use or false links.
