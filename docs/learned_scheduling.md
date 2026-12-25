# Learned scheduling · Milestone 6

## Running locally

Use the [detector installation](../README.md) and [DAVIS and TrackEval setup](scientific_evaluation.md). No new runtime packages are required. The model stays in the ignored run directory. To try the trained policy with a camera, run these commands from PowerShell. Press Q or Esc to close. No database or recording is enabled.

```powershell
Set-Location -LiteralPath 'C:\Users\shote\Documents\PerceptLoop'
.\.venv\Scripts\perceptloop.exe run --source webcam --policy learned --value-model runs/value6/model.json --budget-hz 6 --warmup 5 --backend ssdlite
```

To repeat the experiment, use a fresh output directory and keep the same working directory. For CPU collection add `--device cpu` to the first Python call. Evaluation uses the collection device.

```powershell
$python = '.\.venv\Scripts\python.exe'
$run = 'runs/value-repeat'
& $python scripts/collect_value.py $run
& $python scripts/train_value.py $run
& $python scripts/evaluate_value.py $run --eval-python .venv-eval\Scripts\python.exe
Start-Process "$run/report.html"
```

## Model and protocol

The [experiment configuration](../configs/experiments/value.yaml) lists ten training clips and six new validation clips. Each training rollout samples detector actions with probability equal to its nominal budget divided by 24 FPS. Initial detection and the 500 ms refresh remain mandatory. On each eligible source frame, compare two copies of the tracker over the [same four-frame detection gain target](scientific_evaluation.md). The target measures short-term overlap and extra tracks. It does not penalize identity switches directly.

The 706 training frames produced 2,028 paired examples over three rollouts per clip after omitting the final three positions. Excluding mandatory decisions left 1,974 rows. All rollouts from one clip stay together for leave-one-clip-out evaluation. Ridge regression uses unit slope regularization and an unpenalized intercept. Motion, maximum tile change, normalized elapsed time, capped uncertainty, memory signal presence and two elapsed-time interactions enter the model. The action threshold is the training median predicted gain (0.05666). No validation outcomes set the threshold. Held-clip RMSE was 0.19631 versus 0.19679 for the training-fold mean. Most gain variation remains unexplained.

The frozen model is eight coefficients in JSON. Validation checks the input split, detector checkpoint and model hashes. The local Windows run used Python 3.13.2, PyTorch 2.6.0+cu126, SSDLite320 FP32 and the RTX 500 Ada laptop GPU. All runs used offline frame delivery at an assumed 24 FPS. Mask ID 2 identifies motorcycles separately from riders. Both dog IDs are scored in dogs-jump. Three motorcycle scenes, limited classes and possible related scenes across clips restrict generalization.

The fixed policy calls every 8, 4 or 3 frames. Resource uses the same nominal budget as learned. Uniform knows the final learned call count and clip length and spreads those calls evenly. Each budget has a separate interactive page and summary with all three paired comparisons. Timing includes processing after decode and varies with machine load. The [scheduler contract](architecture.md) describes the soft budget and refresh priority.

## Results on 347 validation frames

The 72 trials cover 6 sequences × 4 methods × 3 rates. Scores are clip means. The last column gives the paired learned minus uniform HOTA difference in percentage points with a 95% bootstrap interval from 10,000 whole-clip resamples. Calls match within each clip for this comparison.

| Target | Learned calls | Learned IDF1 % | Learned HOTA % | Uniform HOTA % | Fixed HOTA % | Resource HOTA % | Difference (95% interval) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 Hz | 46 | 43.93 | 32.80 | 34.54 | 32.80 | 32.80 | −1.74 [−4.76, +0.40] |
| 6 Hz | 88 | 58.94 | 41.95 | 41.48 | 40.53 | 40.53 | +0.47 [−2.18, +2.71] |
| 8 Hz | 106 | 57.55 | 43.25 | 42.71 | 44.20 | 44.02 | +0.54 [−3.23, +4.13] |

Fixed and resource each used 46, 89 and 118 calls respectively. Learned differed from fixed on 0, 45 and 158 decisions. At 8 Hz fixed achieved higher HOTA with 12 more calls. At 6 Hz learned had six identity switches versus eight for uniform. All HOTA intervals include zero. The design supports testing whether scheduling changes, but the small sample provides no clear evidence of a tracking gain. Retain the existing defaults. Compare a gap-only model with the full feature set on new scenes before increasing model complexity.
