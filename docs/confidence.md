# Milestone 14 · Confidence calibration and false-match prevention

**Keep color as the default.** The opt-in confidence check prevented the Milestone 13 car mix-up. It tied color on the expanded restart panel. There is still little evidence about rare false matches.

## Run locally

With the existing virtual environment, local DAVIS data and cached SSDLite weights, run the three commands below from the repository root. Choose a fresh directory. The first command accepts `--device cpu` for CPU reproduction. The second uses the same device as the first.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/calibration_data.py runs/confidence-repeat
& $py scripts/confidence_study.py runs/confidence-repeat
& $py scripts/confidence_report.py runs/confidence-repeat
```

To try the completed local run with temporary memory, use

```powershell
.\.venv\Scripts\python.exe -m perceptloop run --source webcam --policy resource --async-inference --appearance adaptive --match-calibration runs/confidence14/calibration.json --min-match-confidence 0.80
```

Add an explicit `--db` only for intentional local persistence. Long-gap matching requires a separate `--long-reid-hours` setting. The gate also supports color. Hybrid and gallery modes have different score distributions and are rejected. The default cutoff is 0.80. A higher cutoff trades more abstentions for fewer accepted proposals. With this file, a cutoff above 0.889 rejects every proposal.

## What the estimate means

The experiment compares the color histograms of measured boxes from two time windows. It estimates the fraction of same-object pairs in a similarity band for this particular sampling procedure. The model uses no labels at runtime. It cannot estimate a universal probability of identity or guarantee a false-link rate. Deep similarity and detector confidence retain their existing roles in proposal generation.

The nine fitting clips comprise the eight gallery calibration clips plus dogs-jump. The 20 disjoint evaluation clips add rallye, night-race, bmx-trees and motocross-bumps to the Milestone 13 test panel. The car failure was already known. This is a regression study with reused clips. The ordered pairs use the first configured target per sequence. Different clips within a same-class group serve as assumed negatives.

For each half of a clip, sample up to ten evenly spaced frames. Keep the highest-IoU same-class detection with confidence at least 0.55 and annotated overlap at least 0.5. Compare available first-half boxes with second-half boxes. Each ordered clip pair contributes at most one vote per band, regardless of frame count. Multiple bands can share the same pair. The fit had 18 of 21 usable pairs. Evaluation had 36 of 54. This sampling procedure differs from the tracker-based restart test below.

| Similarity | Fit same / total | Smoothed estimate | Evaluation same / total |
|---|---:|---:|---:|
| [0, 0.80) | 2 / 8 | 30.0% | 3 / 19 |
| [0.80, 0.90) | 5 / 11 | 46.2% | 9 / 26 |
| [0.90, 0.96) | 7 / 9 | 72.7% | 11 / 21 |
| [0.96, 1] | 7 / 7 | 88.9% | 12 / 12 |

Add one positive and one negative to each populated band and pool adjacent decreasing estimates using their smoothed counts as weights. Bands with fewer than three original votes cause abstention. The frozen table and 0.80 cutoff effectively require color similarity of at least 0.96. A simple 0.96 veto would therefore make the same decisions here.

Across 78 correlated evaluation votes, mean squared probability error (Brier score) was 0.197. Treating raw color similarity as probability gave 0.376 after averaging squared errors within each pair and band. Expected calibration error was 14.5 percentage points, the count-weighted absolute gap between the estimate and observed fraction in each band. These diagnostic scores precede the track, age, confidence and competition checks.

## Matched end-to-end restart test

All three matchers received the same cached CUDA detections, including SSDLite features, under the [Milestone 13 protocol](adaptive.md). Each reference was reopened with a simulated one-hour gap, a two-hour matching horizon and no gallery. Original color and adaptive outcomes matched the earlier run on all 30 original pairs.

| Matcher | Correct / 13 covered positives | False / 16 covered negatives |
|---|---:|---:|
| Color | 4 | 0 |
| Adaptive | 4 | 1 |
| Adaptive with calibration | 4 | 0 |

Only car-shadow → car-roundabout changed. The verifier proposed a link and the confidence check abstained. Seven of 20 positives and 18 of 34 negatives lacked a qualifying linked track in one or both windows. The added 24 trials provided only seven additional covered pairs. Misses include upstream detection and association effects. Zero observed false links among 16 covered negatives leaves substantial uncertainty.

The run used Windows 11, Python 3.13.2, Torch 2.6.0+cu126, Torchvision 0.21.0 and an RTX 500 Ada Laptop GPU with 4,094 MiB, batch one and FP32. Files under the run directory contain aggregate counts, scores, input and code hashes, restart decisions and a standalone report. No image crops or vectors are required to load the calibration file. This is an offline recognition study. No live latency or sustained performance measurement was made.
