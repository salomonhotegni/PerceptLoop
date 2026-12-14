# Milestone 7 · Can visual signals beat a timer?

The spline model had the highest mean HOTA. Its advantage over the timer remains uncertain. Keep the existing defaults.

## Reproduce locally

Use the [Milestone 6 setup](learned_scheduling.md) with the full DAVIS 2017 TrainVal 480p archive extracted in data/DAVIS. The necessary subset is already available here. The expansion reuses the original training export with a checked hash. Choose a new output directory.

```powershell
Set-Location -LiteralPath 'C:\Users\shote\Documents\PerceptLoop'
$python = '.\.venv\Scripts\python.exe'
$run = 'runs/robust-repeat'
& $python scripts/collect_value.py $run --expand runs/value6
& $python scripts/train_value.py $run --ablate
& $python scripts/robust.py $run --eval-python .venv-eval\Scripts\python.exe
& $python scripts/pressure.py $run
Start-Process "$run/study/report.html"
```

For a CPU run use CPU collection for both stages. The evaluation uses the recorded device. The CLI accepts the new model with `--policy learned --value-model runs/robust7/spline.json --budget-hz 6`. The timer file is timer.json and the complete linear file is model.json.

## Protocol

The [configuration](../configs/experiments/robust.yaml) adds six clips to the original ten. Training uses 3, 6 and 8 Hz rollouts and 3,000 optional decisions. The gain target and leave-one-clip-out regression check follow [Milestone 6](learned_scheduling.md). Timer uses elapsed time and an intercept. Three separate ridge fits omit one signal group including its interactions. The spline adds fixed hinge terms for motion, tile change, elapsed time and uncertainty. All six models use their own training median as threshold. The timer shares pressure, refresh and credit rules with the other variants.

The eight previously unused clips form a custom holdout. Only bmx-trees belongs to official validation. Seven are reserved from the official training partition. We used the masks to check target classes and IDs before fitting. Similar scenes may still be correlated. Same-class unannotated objects can count as false positives. HOTA scores here cannot be compared directly with earlier clip sets.

The Windows run used Python 3.13.2, PyTorch 2.6.0+cu126, SSDLite320 FP32 and an RTX 500 Ada 4 GB. Each model ran offline on all 553 frames at a normalized 24 FPS and a 6 Hz detector target. Uniform sampling is retrospective and uses the exact per-clip call count of each model. Identical counts share a control. The chart shows the linear model's control. The first table uses separate matched controls. Results average clips equally. Intervals use 10,000 paired whole-clip bootstrap samples without correction for multiple comparisons.

| Model | Calls | Decisions differing from timer | HOTA % | HOTA difference vs own uniform control (pp) |
|---|---:|---:|---:|---:|
| Timer | 141 | 0 | 25.91 | +2.19 |
| Linear | 140 | 97 | 25.07 | +1.34 |
| Without motion and local change | 139 | 152 | 23.73 | −0.69 |
| Without memory signal | 141 | 140 | 25.15 | +1.43 |
| Without uncertainty | 140 | 123 | 25.38 | +1.94 |
| Spline | 140 | 149 | 26.20 | +2.47 |

Spline minus timer was +0.28 percentage points (95% interval −1.91 to +2.02). Spline minus matched uniform was +2.47 (+0.68 to +4.46). The latter comparison is exploratory given six model variants and only eight clips. Removing motion changed HOTA by −1.33 points versus linear, removing memory by +0.09 and removing uncertainty by +0.32. These are refitted models with different thresholds and sometimes different call counts. They do not establish causal feature effects. Spline missed all scored targets on rallye. Inspect clip-level results before choosing a policy.

## Paced replay

The queue test used two passes per model and rate with reversed order on the second pass. A temporary MJPG copy of 80 bmx-trees frames was played at 24 and 60 FPS using a two-frame buffer. The faster rate increases arrival pressure. All models processed 160/160 at 24 FPS. At 60 FPS, linear dropped 15/160, timer dropped 19/160 and spline dropped 27/160. Each made 16 detector calls at 60 FPS. Mean end-to-end p95 for processed frames was 55.8, 60.7 and 71.3 ms respectively. Timing starts after decode. The short runs do not establish sustained performance or explain differences in drops. The physical webcam was not used. No tracking score was assigned to dropped frames.

The next test should freeze the spline and timer, use independent videos and score the entire source timeline under sustained pressure.
