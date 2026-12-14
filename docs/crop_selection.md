# Milestone 17 · Compute-matched crop selection

**Keep the heuristic as the default for selective recovery.** The learned ranker added one covered bus trial on nine separate clips. It recovered no additional identities. On the existing panel, a center crop on the heuristic's schedule reproduced every heuristic coverage and link decision. The timing of the extra pass accounted for the only observed pair differences between the two center controls.

## Matched evaluation

A detector pass uses one SSDLite input at 320 pixels. The controls perform one full pass per replayed request and the same number of square crop passes **within each enrollment and query window**. The baseline uses the Milestone 16 planner. Center and learned placement replay its exact request indices. Periodic places the same number of center crops at evenly spaced interval midpoints. Periodic needs the final window length and count, so it is an offline comparison only.

The independent placement check uses nine sequences outside training and the Milestone 16 panel. These sequences have appeared elsewhere in the project. Each sequence supplies one same-object restart and no different-object trials. All controls used 307 full passes and 80 crops.

| Method | Target detections / 307 | Linked measurements / 307 | Covered / 9 | Correct returns | Mean detector ms |
|---|---:|---:|---:|---:|---:|
| Heuristic | 218 | 202 | 6 | 2 | 75.3 |
| Center at heuristic times | 216 | 202 | 6 | 2 | 75.0 |
| Periodic center | 216 | 202 | 6 | 2 | 75.2 |
| Learned placement | 214 | 200 | 7 | 2 | 75.1 |

The learned model moved 69 of 80 proposed crops. Only the bus trial changed coverage. The reference and query IDs differed. Boat and planes-water linked correctly in all four arms.

On the 54-pair panel, all matched methods used 858 full requests and 301 supplemental passes. The heuristic reproduced the previous milestone's outcomes. Of the 858 requests, 816 had an annotated target. Repeated query windows count once per trial.

| Method | Target detections | Linked measurements | Covered / 54 | Correct returns | False links | Mean detector ms |
|---|---:|---:|---:|---:|---:|---:|
| Heuristic | 564 | 493 | 33 | 4 / 14 | 0 / 19 | 62.9 |
| Center at heuristic times | 564 | 495 | 33 | 4 / 14 | 0 / 19 | 63.5 |
| Periodic center | 558 | 493 | 29 | 4 / 13 | 0 / 16 | 63.8 |
| Learned placement | 562 | 494 | 33 | 4 / 14 | 0 / 19 | 64.1 |

The periodic schedule lost the mbike-trick reference, affecting one positive and three negative pairs. The learned model moved 217 of 301 proposals. No method added a correct return. Zero observed false links on this small sample cannot establish safety on other scenes.

Detections require the configured label and IoU of at least 0.5. Linked measurements additionally require a memory ID. Pair coverage requires both windows to contain such a measurement. Identity scoring compares the last qualifying reference ID with the first qualifying query ID. Detector times reuse measured full and supplemental costs for identical inputs and boxes. They exclude planning, tracking, disk access and memory updates. Equal pass counts do not guarantee identical wall time.

## Training and limitations

Nine calibration clips from the earlier confidence study supply the training split. For each visible target missed at IoU 0.5, evaluate center and both end squares. Reward the gain in best same-class IoU plus one for crossing 0.5. Subtract the within-frame mean of each feature and reward, then fit ridge regression with unit regularization. Features use grayscale changes, Laplacian edge density, contrast, brightness and centrality. The same detector threshold, boundary filter and duplicate suppression apply across arms.

Only 48 of 120 missed frames gave different rewards across positions. Dog-gooses and dogs-jump contributed 41 of those 48. Frame samples within a sequence are correlated. The training reward addresses localization and omits identity persistence and false-positive costs. The ranker can choose the heuristic proposal as a fourth position during evaluation. It sees no annotations at runtime. Split names and digests are checked for overlap. The seven weights were frozen before evaluation.

## Closed-loop behavior

With the ranker influencing later track state, the separate set used 81 crops and the panel used 300. Coverage and identity results matched the locked learned arm in both sets. These counts fall outside the equal-budget comparison.

The production pipeline ran asynchronously at 30 source fps on ten seconds of bear, boat, horsejump-low and sheep. Two trials per method used reversed order on the second pass with five warmups each. The resource policy used adaptive appearance, the frozen confidence table and the standard 250 ms deadline. Counts are totals and p95 columns average the two trial percentiles.

| Planner | Processed | Inferred | Crops | Moved | Frame p95 | Delivery p95 |
|---|---:|---:|---:|---:|---:|---:|
| Heuristic | 600 | 158 | 42 | 0 | 4.50 ms | 129.3 ms |
| Learned | 600 | 147 | 39 | 30 | 3.98 ms | 134.7 ms |

No frames were dropped and no results were stale. Headless frames can use predicted tracks before the worker delivers detections. Delivery time includes waiting for the worker. The two heuristic trial delivery percentiles differed by 36 ms. These short timing trials leave the relative latency uncertain and do not measure identity accuracy. Peak PyTorch allocation reached 45 MiB. The machine ran Windows 11, Python 3.13.2, Torch 2.6.0+cu126 and Torchvision 0.21.0 on an RTX 500 Ada Laptop GPU with 4,094 MiB. All detector passes used FP32 batch one.

## Reproduction

Use the project environment, local DAVIS data, cached SSDLite weights and [Milestone 14 calibration](confidence.md). From the repository directory choose a fresh run directory. Training accepts `--device cpu` and the other studies inherit the device. The study and paced scripts accept `--prior` for another calibration directory.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/train_crops.py runs/crops-repeat
& $py scripts/crop_study.py runs/crops-repeat
& $py scripts/crop_paced.py runs/crops-repeat
& $py scripts/crop_report.py runs/crops-repeat
```

For an experimental session using the local fitted weights and temporary memory, run

```powershell
.\.venv\Scripts\python.exe -m perceptloop run --source webcam --policy resource --async-inference --appearance adaptive --match-calibration runs/confidence14/calibration.json --selective-recovery --crop-model runs/crops17/crop.json
```

Omit `--crop-model` for the heuristic. The experiments used only local clips and temporary databases. The [runtime contract](architecture.md#learned-crop-placement) explains the proposal and selected-box trace fields.
