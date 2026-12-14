# Milestone 13 · Adaptive object memory

Use color for routine runs. The experimental verifier added a false link and recovered no additional returns on this small panel. Results are exploratory because these DAVIS sequences were used in previous studies.

## Runtime

Select `--appearance adaptive` with SSDLite. The default `--embedding-budget 2` allows two CPU pooling requests per accepted detector result. The range is 0 through 8. Zero disables pooling. The detector still transfers a feature grid for results with non-person boxes. Reusing the detector keeps one model resident. ShuffleNet remains an offline experiment.

Clear color matches follow existing gates. If the best eligible score is within 0.10 below the cutoff or the lead is insufficient, a query with confidence at least 0.75 can request verification. Candidates within the leader's margin (0.08 short, 0.12 long) need unexpired anchors. Distant candidates need three hits and previous confidence at least 0.75. More than eight contenders, missing evidence, a deep cosine below 0.91 or a lead below 0.08 prevent verification. These experimental cutoffs are uncalibrated. A clear color match can still be wrong.

Queue occupancy at least 50%, sampled GPU utilization at least 95% or free GPU memory below the configured floor suppresses pooling. Unverified ambiguous arrivals get separate uncertain identities. Remaining budget can enroll a confirmed non-person observation at confidence 0.75 or higher. Each object holds at most one 672-float reference (2,688 bytes plus SQLite overhead). Memory is temporary unless an explicit database is supplied. Forgetting the parent removes its anchor. The grid and crops are never written to the database.

## Reproduce

From the repository root with the local DAVIS data and cached SSDLite weights, choose a fresh directory.

```powershell
.\.venv\Scripts\python.exe scripts/adaptive_study.py runs/adaptive-repeat
.\.venv\Scripts\python.exe scripts/adaptive_report.py runs/adaptive-repeat
```

The study saves input and source digests, environment, trial outcomes and timing summaries. The report can be regenerated from the JSON files. The local run used Windows 11, Python 3.13.2, Torch 2.6.0+cu126, Torchvision 0.21.0 and an RTX 500 Ada Laptop GPU with 4,094 MiB, batch one, FP32.

## Restart recognition

The [gallery protocol](gallery.md) uses up to 30 enrollment frames from the first half, then six query frames starting at 75% of each sequence. Each query starts from a copy of the reopened reference database with an artificial one-hour clock gap and a two-hour matching horizon. Gallery size is zero. All matchers share cached detections with eager features. Coverage requires an associated track at IoU 0.5 or greater on both sides. Four positives and four negatives were uncovered.

| Matcher | Correct / 12 covered returns | False links / 10 covered negatives |
|---|---:|---:|
| Color | 4 | 0 |
| Hybrid | 0 | 0 |
| Adaptive | 4 | 1 |

The only accepted deep check among six was the false link from car-shadow to car-roundabout. The 16 enrollment databases held 22 anchors totaling 59,136 bytes of vector payload. A simulated delay measures restart behavior and provides no evidence of real hour-long stability.

## Paced replay

The production pipeline ran asynchronously at 30 source fps on ten seconds of 854 × 480 MJPG from car-roundabout, dog, horsejump-high and blackswan. Each mode used the resource scheduler and five warmups. The second pass reversed mode order. Timing includes the actual runtime feature path. Values are means of two per-run p95s. Frame latency ends at headless output. Detector delivery measures the age of an input when the worker result is collected.

| Matcher | Frame p95 ms | Delivery p95 ms | Inferences | Stale | Dropped / captured |
|---|---:|---:|---:|---:|---:|
| Color | 4.36 | 133.4 | 146 | 1 | 0 / 600 |
| Hybrid | 4.62 | 122.9 | 135 | 0 | 0 / 600 |
| Adaptive | 4.50 | 109.3 | 145 | 0 | 0 / 600 |

Adaptive pooled 22 vectors across 145 detector calls, including 18 enrollments and four checks. Peak PyTorch allocation reached 45.0 MiB in each mode. Scheduling varied between runs. Color delivery p95 ranged from 108.1 to 158.8 ms. Two short repeats cannot establish a speed advantage or isolate the cost of the grid transfer. The paced clip has no identity score here. Webcam behavior and sustained memory use remain untested in this study.
