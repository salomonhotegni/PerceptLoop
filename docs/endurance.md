# Milestone 25 — Endurance and resource limits

**Use CUDA for the tested 200 ms delivery target when available.** All three CUDA delivery p99 values fell below 200 ms, with 45 stale requests overall. CPU delivery exceeded the target at p95 in every run. Neither device guarantees a deadline. Keep the CPU limitation visible in local release examples.

[Interactive report](../runs/endurance25/report.html) · [Full results](../runs/endurance25/summary.json) · [Environment and hashes](../runs/endurance25/manifest.json)

## Measurements

Each headless trial captured 18,000 frames over 600.007–600.105 seconds. Frame age measures processed frames from decode readiness through output. Delivery measures detector submission through collection, including stale requests and shutdown drains. All percentiles below are milliseconds from complete traces. Runs are in execution order.

| Trial | Processed | Dropped | Requests | Stale | Frame p95 / p99 | Delivery p95 / p99 | Covered targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 CUDA | 17,991 | 9 | 3,568 | 22 | 8.54 / 16.12 | 149.91 / 184.17 | 15,242 |
| 1 CPU | 17,936 | 64 | 2,416 | 491 | 7.99 / 17.08 | 373.81 / 752.62 | 9,848 |
| 2 CPU | 17,986 | 14 | 2,674 | 388 | 8.17 / 17.11 | 343.01 / 788.92 | 11,116 |
| 3 CUDA | 17,965 | 35 | 3,536 | 20 | 8.58 / 16.24 | 151.68 / 187.16 | 15,120 |
| 4 CUDA | 17,990 | 10 | 3,659 | 3 | 8.50 / 15.90 | 146.19 / 168.76 | 15,298 |
| 5 CPU | 17,956 | 44 | 2,210 | 357 | 7.42 / 17.65 | 556.40 / 1,662.38 | 9,286 |

Of 108,000 captures, 176 dropped and 107,824 were processed. Of those, 89,761 skipped detection and 18,063 submitted requests. The worker accepted 16,782 and discarded 1,281 as stale. Five trials drained a final request. All finished with zero pending frames and zero rendered frames.

CUDA had 45 stale requests out of 10,763 (0.42%). CPU had 1,236 out of 7,300 (16.93%). Of the CPU misses, 1,215 came after the first minute of their respective trials and 1,154 spent more than 200 ms in primary inference alone. CPU trial 1 had 142 stale requests in minute nine. Removing startup or speeding up result collection alone cannot account for this pattern. The traces do not establish the underlying cause of slow primary calls.

The tracker can predict while detection is pending. Class-matched overlap at IoU ≥ 0.5 covered 45,660 of 54,000 annotated frames on CUDA and 30,250 on CPU. Drops count as uncovered. These are repeated clips with one scored target per frame. Coverage does not establish identity accuracy, accuracy on new clips or live camera latency.

## Memory and storage

RSS columns use MiB. Each minute level is the median of six ten-second RSS medians. Peak includes the extra start and exit readings. The final two columns show retained SQLite rows after reopening.

| Trial | Minute 2 | Minute 9 | Minute 10 | Sampled peak | Events | Views |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 CUDA | 1247.50 | 1249.10 | 1249.58 | 1254.33 | 7993 | 4950 |
| 1 CPU | 652.83 | 654.27 | 652.81 | 655.56 | 7751 | 6147 |
| 2 CPU | 652.39 | 652.54 | 654.00 | 657.27 | 7767 | 5852 |
| 3 CUDA | 1244.14 | 1244.93 | 1245.08 | 1249.67 | 7019 | 4782 |
| 4 CUDA | 1241.30 | 1237.94 | 1239.96 | 1247.26 | 8083 | 4964 |
| 5 CPU | 651.93 | 653.92 | 652.47 | 656.50 | 7778 | 6165 |

From minute two to ten, RSS changed by −1.34 to +2.08 MiB. Within each run, the range of ten-second medians after minute one stayed below 5.5 MiB. The largest increase was trial 0, with only 0.49 MiB added from minute nine to ten. The fixed cache occupied 2,174,976 array bytes at exit in every trial. No consistent sustained growth appeared across repeats. These short sampled runs cannot rule out slower leaks or brief spikes.

PyTorch peaked at 44.99 MiB allocated and 60 MiB reserved in each CUDA process. Median ten-second allocator maxima were unchanged at minutes two, nine and ten (13.34 allocated, 60 reserved). Only idle-worker samples carry allocator readings, with 198–211 such samples per CUDA trial. NVML reported at least 3,754.51 MiB free device-wide when sampled. Allocator readings exclude driver overhead. These runs did not stress the 512 MiB free-memory guard.

Every database reached 512 objects. SQLite sequence numbers minus live rows indicate removal of 144–331 objects and 2,304–5,296 events per run. All reopened counts matched, with at most 16 views per object, integrity OK and no foreign-key violations. Database size stayed at or below 4.26 MiB in sampled and final readings. Eviction exercised capacity limits. The seven-day expiry period exceeds this test duration. See the [separate lifecycle controls](sustained.md) for simulated aging.

## Reproduction

Use the project virtual environment with the existing local DAVIS data, cached SSDLite weights, calibrated matcher at `runs/confidence14/calibration.json` and CUDA support. Allow over an hour and several GB of temporary space. Use a fresh output directory.

```powershell
.\.venv\Scripts\python.exe scripts/sustained.py runs/endurance25 --endurance
.\.venv\Scripts\python.exe scripts/endurance_report.py runs/endurance25
```

The runner repeats bear, boat, horsejump-low and sheep in an 854 × 480 MJPG replay at 30 FPS. Each fresh process uses five warmups, FP32 batch one, the resource policy, adaptive appearance, selective recovery, cached robust memory, asynchronous deadline-aware event delivery and immediate identity assignment. The identical 480-object seed starts about one hour old. A three-hour matching horizon keeps it eligible through all six trials. Capacity is 512 objects and 8,192 events. The temporary video and individual database copies are removed after the study. Keep the traces and calibration local.

Measured on Windows 11 with Python 3.13.2, OpenCV 4.11.0, PyTorch 2.6.0+cu126, torchvision 0.21.0+cu126 and an RTX 500 Ada Generation Laptop GPU (4,094 MiB). This is a paced endurance test of one selected configuration. It does not compare policies, certify an FPS target or cover Linux, A100 or an actual webcam.
