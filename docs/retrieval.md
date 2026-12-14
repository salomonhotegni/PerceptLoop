# Milestone 19 — High-performance visual memory retrieval

From the repository root, use the existing virtual environment. No extra dependencies are needed.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m perceptloop run --source webcam --policy resource --async-inference --selective-recovery --appearance adaptive --match-calibration runs/confidence14/calibration.json --long-reid-hours 2 --robust-memory --fast-retrieval
```

This example uses the local calibration artifact and temporary memory. Persistence requires an explicit database path. YAML profiles can set `fast_retrieval: true` together with robust memory. Omit the flag or use `--no-fast-retrieval` for scalar search. See [cache lifecycle and telemetry](architecture.md#fast-visual-memory-retrieval).

## Reproduce the comparison

Use the [Milestone 18 inputs](identity.md), its frozen outputs and a fresh destination. The replay verifies input hashes and shares detector predictions between methods at fixed crop positions. It fails on any changed trial, evidence, view count or event total. The report opens locally in a browser.

```powershell
& $py scripts/identity_study.py runs/retrieval-repeat --verify-retrieval runs/identity18
& $py scripts/retrieval_cost.py runs/retrieval-repeat
& $py scripts/retrieval_report.py runs/retrieval-repeat
```

Both modes reproduced 54 panel trials and 9 holdout trials exactly. The panel recovered 5 of 14 covered positives with zero false merges among 19 covered negatives. The holdout recovered 3 of 6 covered positives and had no negative controls. These small sets leave substantial uncertainty about other scenes.

## CPU association cost

Measured on Windows 11 with Python 3.13.2 and NumPy 2.1.2. The separate SSDLite replay used Torch 2.6.0+cu126, Torchvision 0.21.0 and an RTX 500 Ada Laptop GPU (4,094 MiB), FP32, batch one.

Each synthetic arrival uses a fresh in-memory SQLite backup with 16 one-hot views per same-class object. Latest views differ from the query. Earlier views match for zero, one or all objects. The timer wraps one memory update including association, maintenance and writes. Cold starts with empty arrays. Warm preloads the histories outside timing. Database setup, disk I/O, camera and detector time are excluded. Each case rotates mode order, discards one round and retains 12 paired rounds. The script checks decisions and evidence before writing raw timings to `cost.json`.

At 512 objects, median / p95 milliseconds were as follows.

| Arrival | Scalar | Cold | Warm |
| --- | ---: | ---: | ---: |
| No match | 30.34 / 39.48 | 20.51 / 26.09 | 5.07 / 6.40 |
| One return | 29.22 / 38.59 | 20.71 / 25.67 | 4.70 / 6.02 |
| Competing matches | 30.37 / 34.37 | 21.02 / 25.51 | 4.52 / 5.15 |

History SELECT counts were 512 by construction for scalar, one measured cold and zero measured warm. Cache arrays occupied 2,174,976 bytes at this size. The parent scan and other database work remain. The p95 is descriptive with only 12 observations. A single returning object took 0.33 ms scalar, 0.46 ms cold and 0.35 ms warm at the median. Frequent updates can invalidate cached histories. Sustained file-backed latency, process memory and live frame age remain unmeasured.
