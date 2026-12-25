# Resource-aware inference

## How to run

From the checkout use the project environment. The study writes a new directory each time. The optional evaluator needs the separate [TrackEval environment](temporal_evaluation.md).

```powershell
.\.venv\Scripts\perceptloop run --source webcam --policy resource --budget-hz 6 --warmup 5 --backend ssdlite
.\.venv\Scripts\perceptloop benchmark --source video.mp4 --policy resource --roi --trace runs/regions.jsonl --backend ssdlite
.\.venv\Scripts\python scripts/budgets.py runs/study --eval-python .venv-eval\Scripts\python.exe
.\.venv\Scripts\python scripts/resource_video.py .cache/vtest.avi runs/real
.\.venv-eval\Scripts\python scripts/evaluate.py runs/real/crossing
.\.venv\Scripts\python scripts/features.py .cache --device cuda
```

Replace video.mp4 with a local video. Use separate files for each scene and descriptor mode if opting in to --db. Download [OpenCV vtest.avi](https://github.com/opencv/opencv/blob/4.11.0/samples/data/vtest.avi) only for the natural replay. The feature check uses [dog.jpg](https://github.com/pytorch/hub/blob/master/images/dog.jpg), [dog1.jpg](https://github.com/pytorch/vision/blob/main/gallery/assets/dog1.jpg) and [dog2.jpg](https://github.com/pytorch/vision/blob/main/gallery/assets/dog2.jpg) from the public PyTorch examples. The script prints input hashes. No external model or annotation service is required.

## Decision rule

The uncertainty policy projects each filter's position covariance to the current source time without advancing its state. Its score is the largest predicted standard deviation divided by the shorter box side, raised to at least the miss count. The default trigger is 0.18. This is a risk heuristic, not a calibrated probability.

Resource mode considers memory signals at the projected boxes, uncertainty, global motion and local change in that order. The first detector call and full refresh at the first available frame after refresh_ms take priority. For ordinary requests the minimum spacing in source milliseconds is the larger of 1000 / budget_hz and 1000 × estimated_cost_ms / compute_ms. Defaults are 10 calls and 600 detector milliseconds per source second. The cost estimate starts at the first synchronized call and gives each new sample weight 0.2. It includes preprocessing, output transfer and any feature pooling. It excludes tracking and SQLite work.

The first applicable pressure rule wins.

- Below min_free_mib (512 by default), defer discretionary calls until the full refresh.
- At least half the live or paced queue still waiting after dequeue doubles spacing. Offline backpressure is excluded.
- Device utilization at least 95% multiplies spacing by 1.5.

NVML samples physical GPU 0 roughly once per second with the monitor extra. Missing telemetry disables those signals. Budgets are soft. A refresh can exceed the requested rate or coincide with low memory. The existing CPU fallback handles CUDA allocation failure. Inspect budget_overrides, max_full_gap_ms and the JSONL demand, reason, load, cost_ms, uncertainty, spacing_ms, pressure and roi fields. Setting --ablate to memory, uncertainty, motion, local or pressure removes that decision signal. Memory bookkeeping continues for comparable workloads.

## Optional crop and appearance paths

With --roi a localized change can direct a single detector call to a window 40% of frame width and height around the strongest changed tile. Broad changes covering at least 12% of the thumbnail, urgent memory triggers and refreshes use full frames. A crop is eligible only when one more scheduled interval fits before full refresh. SSDLite still processes a 320-square input by default. Crops increase local scale and do not imply cheaper convolution. Only the covered thumbnail region is replaced. Output boxes return to source coordinates. Artificial crop-edge truncations are rejected. Only fully covered unmatched tracks accumulate misses. Track expiry still applies.

With --appearance hybrid, SSDLite pools its first MobileNetV3 feature map over each non-person detection and L2-normalizes the 672 channels. Memory concatenates the color vector and learned vector with square-root weights for a 35% color and 65% learned similarity. Existing confidence, ambiguity and similarity gates still apply. The 736-float descriptor is incompatible with a 64-float color database. Existing nonempty descriptors are length checked before updates. Keep different models and resolutions in separate databases. This is a detection-trained feature, with no identity fine-tuning. Cheap frame checks still use color. The feature map is transient and no second model is loaded.

## Controlled comparison on 13 December 2026

The pinned 120-frame [discovery fixture](temporal_evaluation.md) uses a CPU contour detector. Each retrospective uniform baseline places N calls at floor(i × 120 / N), using the resource policy's realized N. This matches invocation count, not total compute. It gives the control advance knowledge of clip length. Each row pair reports resource / uniform. The study also saves measured latency, detector time, RSS, ID switches and the nondominated call-count/HOTA frontier for all 29 configurations.

| Target Hz | Calls each | HOTA | IDF1 | Discovery delay, frames | p95 ms |
|---|---:|---|---|---|---|
| 3 | 12 | 0.8768 / 0.8768 | 0.9753 / 0.9753 | 4 / 4 | 2.29 / 1.00 |
| 6 | 23 | 0.9377 / 0.9366 | 1.0000 / 0.9939 | 0 / 2 | 3.24 / 1.17 |
| 10 | 34 | 0.9478 / 0.9550 | 1.0000 / 0.9969 | 0 / 1 | 3.08 / 1.83 |

At 6 Hz, removing memory gave HOTA 0.6964 with 22 calls. Removing local change gave 0.8809 with 20, and removing uncertainty gave 0.9299 with 18. Removing global motion or pressure had no effect on this fixture. Ablations share target rates but actual counts differ. The first implementation compared memory at the last measured position and lost the target when it stopped. Projecting the position before comparison fixed that case. The fixture therefore informed development. It is not held-out evidence. These small differences do not establish superiority.

## Natural replay

The first 180 frames of the 10 FPS OpenCV clip ran on the local RTX 500 Ada with SSDLite320 FP32, five warmup calls, a two-frame queue and tracking. Resource runs targeted 6 Hz. One detector instance was reused sequentially. Every row processed 180 frames without a drop. The shared PyTorch peak was 44.99 MiB allocated and 60 MiB reserved. RSS is the sampled process peak. Timing includes trace overhead in throughput. Offline queue latency is distinct from paced delivery.

| Mode | Calls (crops) | Total detector ms | Wall s | End-to-end p95 ms | RSS MiB |
|---|---:|---:|---:|---:|---:|
| Full offline | 180 (0) | 7312 | 7.39 | 197.95 | 1225 |
| Uncertainty offline | 92 (0) | 4059 | 4.16 | 172.68 | 1225 |
| Resource offline | 89 (0) | 4120 | 4.44 | 117.89 | 1227 |
| Resource + ROI offline | 90 (44) | 4436 | 4.81 | 126.62 | 1226 |
| Resource + ROI paced | 90 (44) | 4987 | 17.97 | 63.69 | 1222 |

Only the previously selected [11-frame crossing](object_memory.md) has annotations. In this region the three full-view approaches scored zero HOTA and IDF1. Automatic ROI scored HOTA 0.1957 and IDF1 0.25 with four identity switches. Earlier manual cropping used knowledge of the targets and independently initialized trackers. Automatic ROI remains experimental. Overall clip accuracy is unknown.

## Live check

One short headless 720p webcam run with --policy resource --budget-hz 6 --warmup 5 --limit 180 processed 180 of 196 captured frames, evicting 16. It processed 25.40 frames/s and made 31 detector calls (4.38 fresh predictions/s). Median end-to-end latency over all processed frames was 3.69 ms and p95 was 95.90 ms. These include prediction-only frames. There was one queue deferral. No video, trace or persistent object database was saved. The scene and device load were uncontrolled, so these numbers should not be compared directly to earlier webcam runs.

## Feature and pressure checks

The CUDA hybrid similarity to the original dog was 0.998 at 95% brightness and 0.609 and 0.729 for the two different dogs. CPU gave the same decisions. At 85% brightness the detector missed the dog at its 0.4 default. A diagnostic 0.05 cutoff exposed a 0.352 CUDA confidence and a 0.348 CPU confidence. The script marks this as a miss regardless of descriptor score. These examples do not demonstrate improved reidentification over color alone.

On the repeated 45-frame dog clip, requesting a deliberately unattainable 5000 MiB of free VRAM triggered eight deferrals and six calls. With pressure disabled, two separate processes made seven calls each and recovered the stored dog ID on the second run. This exercised the controller without exhausting memory. Test coverage also injects synthetic queue and utilization pressure.
