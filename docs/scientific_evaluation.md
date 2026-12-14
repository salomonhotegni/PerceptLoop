# Natural-video pilot · Milestone 5

The 6 Hz resource policy saved 358 detector calls compared with full inference on 480 validation frames. Uniform sampling matched its call count and scored slightly higher. The sample leaves the direction of the difference uncertain.

## Reproduce the study

Use the detector setup in the [README](../README.md) and the separate [TrackEval environment](temporal_evaluation.md). The prepared local dataset and weights are already available on this machine. For another checkout, obtain [DAVIS 2017 TrainVal 480p](https://davischallenge.org/davis2017/code.html) under its terms. Extract the [archive](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip) into a fresh data directory so data/DAVIS contains JPEGImages, Annotations and ImageSets. The archive SHA-256 was `e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492`. Keep clips, weights and run outputs local.

Use a new run directory. The study also accepts `--device cpu` for a separate experiment. Run each export once per study.

```powershell
Set-Location -LiteralPath 'C:\Users\shote\Documents\PerceptLoop'
$python = '.\.venv\Scripts\python.exe'
$run = 'runs/my-study'
& $python scripts/study.py $run --eval-python .venv-eval\Scripts\python.exe
& $python scripts/retrieval.py $run
& $python scripts/policy_data.py $run
& $python scripts/counterfactual.py $run
& $python scripts/report.py $run
Start-Process "$run/report.html"
```

The [configuration](../configs/experiments/davis.yaml) records the seed, split, class mapping and search space. The manifest contains package versions, settings, environment and source, weight and input hashes at study time. Selection precedes validation. Keep the manifest, selection, raw traces, measurements, train and validation scores and summary together. The HTML embeds aggregate results and works offline.

## Protocol

- Use five official training clips (347 frames) and eight distinct validation clips (480 frames). Check split membership and reject duplicate sequence digests. Normalize source time to 24 FPS for every clip. This is an experimental assumption.
- Convert indexed mask ID 1 to a tight half-open bounding box, ignoring void pixels. Score all tracks of the configured class including predictions with TrackEval HOTA, IDF1 and CLEAR identity switches. Same-class background objects can incur false positives. This custom tracking task differs from DAVIS segmentation. A separate MOT-style reader converts one-based marked class rows and has fixture coverage only. Official distractor handling remains open.
- Use SSDLite320 FP32, batch one, confidence 0.4 and five warmup calls. The Windows run used Python 3.13, PyTorch 2.6.0+cu126, torchvision 0.21 and an RTX 500 Ada 4 GB. Offline decoding contributes to wall time. Frame latency starts after decoding. There is no live queue contention. Timing varies with machine load.
- Select the largest mean training HOTA minus 0.1 times mean call fraction. Break ties by fewer calls and then name. All four settings achieved 70.66% HOTA and 88 calls. The tie selected grid-0 (uncertainty 0.12, motion 0.01). No threshold benefit was demonstrated.
- Randomize policy order with seed 42. Run uniform last to distribute the selected call count evenly per clip using known sequence length. This retrospective comparator needs the final budget in advance. The study executed 20 training and 64 validation trials.

## Local results

Quality and p95 are unweighted means of clip metrics. Calls and switches are totals. The report lets readers change either axis and inspect individual clips.

| Policy | Calls | HOTA % | IDF1 % | Switches | Mean clip p95 ms |
|---|---:|---:|---:|---:|---:|
| Full | 480 | 52.17 | 57.99 | 9 | 52.65 |
| Motion | 428 | 52.17 | 57.99 | 9 | 53.64 |
| Memory | 439 | 52.16 | 57.99 | 9 | 56.39 |
| Fixed every five | 97 | 54.13 | 66.07 | 3 | 46.52 |
| Uncertainty | 76 | 46.83 | 57.33 | 5 | 44.12 |
| Resource defaults at 6 Hz | 122 | 57.33 | 70.52 | 3 | 49.42 |
| Selected | 122 | 57.55 | 70.95 | 3 | 51.64 |
| Uniform | 122 | 57.86 | 71.55 | 2 | 49.82 |

Selected minus uniform was −0.31 percentage points in HOTA (95% interval −1.50 to +0.85) and −0.60 points in IDF1 (−1.87 to +0.79). Resample paired whole clips 10,000 times. Eight convenience clips, potentially correlated driving scenes and a single timing pass limit generalization. Mean detector time was 277.69 versus 270.60 ms per source second. Call savings alone cannot establish live speedup.

## Object returns and training exports

The retrieval probe uses two six-frame windows at 25% and 75% with an imposed three-second gap. Match the last reference and first query observations to ground truth at IoU ≥ 0.5 for scoring. Eight same-clip returns and four ordered same-class distractor pairs yielded 8/12 covered pairs per method. Both recovered 3/8 returns including uncovered cases in the denominator. Color made one false merge and hybrid made zero. This small constructed probe cannot establish reliable re-identification.

The imitation export includes 347 actions. Every training action followed a four-frame timer, as did seven validation clips. Only drift-chicane deviated. Training on these labels alone could reproduce periodic sampling.

The second export uses a seeded 25% random rollout with initial detection and forced refresh. Compare detecting now against skipping from identical tracker states, followed by three prediction-only frames. Drop the final three positions per clip. For a visible target score twice the best IoU divided by one plus the same-class track count. For absent targets score one only if no such tracks exist. Average over four frames. Of 332 comparisons, detection improved this proxy by over 0.01 in 213, reduced it by over 0.01 in 36 and gave similar scores in 83. These overlapping windows are dependent and the proxy omits long-term identity errors.

Use only the features object as input. Keep targets, rollout decisions, frame and sequence identifiers separate. Hold out entire scenes. No learned scheduler was fitted. The next experiment should compare predicted gain with fixed intervals at multiple budgets on fresh clips.
