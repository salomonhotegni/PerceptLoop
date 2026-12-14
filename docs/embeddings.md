# Milestone 12 · Visual object embeddings

**Decision.** Keep the live matcher unchanged. ShuffleNetV2 recovered the most confirmed returns in this small study, but both new encoders linked car-shadow to car-roundabout incorrectly. The crop encoders are offline experiments. They do not change existing databases or add a second model to the live pipeline.

## Reproduce

Use the [project detector environment](../README.md) and the [gallery study](gallery.md) DAVIS subset. The installed Torchvision package supplies the model definitions. First execution downloads missing weights to the project cache. The manifest records checkpoint hashes. Keep weights and clips local and review their terms before distributing them. Use a fresh run directory.

```powershell
Set-Location -LiteralPath 'C:\Users\shote\Documents\PerceptLoop'
$python = '.\.venv\Scripts\python.exe'
$run = 'runs/embedding-repeat'
& $python scripts/embedding_study.py $run
& $python scripts/embedding_report.py $run
Start-Process "$run/report.html"
```

Add `--device cpu` to the study command for a separate CPU run. The report can be rebuilt from the stored JSON. The files include a manifest, coverage by window, thresholds, resource profiles and per-pair results.

## What the comparison measures

The study reuses the gallery protocol's eight calibration clips and sixteen separate evaluation clips. These sequences appeared in previous experiments. The evaluation set has 16 same-object returns and 14 ordered same-class distractor pairs. Several pairs share footage. The scores are exploratory and do not estimate real-world long-term recognition reliability.

For each clip, six-frame windows start at 25% and 75% of the sequence. Use the last eligible reference observation and first eligible query observation. Two input conditions separate recognition quality from localization.

- **Annotated boxes** use visible target masks converted to rectangles. One return lacked a visible query target.
- **Confirmed detections** use SSDLite boxes on confirmed tracks with the target class and at least 0.5 IoU against the mask box. The tracker restarts per window. Ground truth selects the correct target for scoring, which makes the experiment easier than searching an unrestricted gallery. Eligible frames may differ from the annotated condition. Descriptor comparisons within each condition share identical boxes.

Scores are cosine similarities between single observations. Each descriptor gets a cutoff from 0 to 1 in increments of 0.01 using annotated calibration pairs. Minimize false links, then maximize recoveries, then choose the highest tied cutoff. Freeze that value for every evaluation condition. There is no gallery support gate, identity history or confidence penalty. These results cannot be compared directly to Milestone 11 restart recall.

## Local measurements

| Descriptor | Cutoff | Annotated correct / 15 | Annotated false / 13 | Confirmed correct / 10 | Confirmed false / 10 | Confirmed AUC |
|---|---:|---:|---:|---:|---:|---:|
| Color | 0.95 | 7 | 1 | 4 | 0 | 0.84 |
| SSDLite | 0.91 | 3 | 0 | 1 | 0 | 0.79 |
| Color + SSDLite | 0.93 | 3 | 0 | 2 | 0 | 0.84 |
| MobileNetV3 Small | 0.87 | 7 | 1 | 5 | 1 | 0.78 |
| ShuffleNetV2 0.5× | 0.75 | 9 | 1 | 6 | 1 | 0.87 |

AUC is the fraction of available positive-negative score comparisons won by the positive, with ties worth half. Of 16 returns, bmx-bumps lacked the target in the query window. Four clips had no qualifying detection on at least one side (libby, mbike-trick, drift-chicane and drift-straight). Bike-packing lacked a confirmed reference track. ShuffleNet recovered 6 of the remaining 10 and rejected 4. Counting all 16 trials gives 37.5% recovery. Four of 14 distractor pairs were unavailable for confirmed-box scoring.

### Controlled perturbations

These tests compare the annotated reference frame against a transformation of itself. They measure sensitivity to one change under fixed content. The perspective test compresses the left edge of the box to 68% height through a planar warp. It cannot reveal unseen surfaces or simulate actual viewpoint changes. The scale test shrinks the frame about the target center and adjusts the box. Darkening reduces pixel intensity to 55%.

| Descriptor | Darkened | Scale 55% | Perspective |
|---|---:|---:|---:|
| Color | 0 / 0 | 16 / 2 | 16 / 1 |
| SSDLite | 16 / 0 | 1 / 0 | 16 / 0 |
| Color + SSDLite | 5 / 0 | 1 / 0 | 16 / 0 |
| MobileNetV3 Small | 16 / 0 | 16 / 0 | 16 / 0 |
| ShuffleNetV2 0.5× | 16 / 0 | 16 / 0 | 16 / 1 |

Each cell gives correct returns out of 16 followed by false links out of 14. The crop encoders resize the complete box to 224 × 224, which largely reverses the scale change. SSDLite uses a full-frame feature grid. This difference in spatial context is part of the comparison.

### Cost on the RTX 500 Ada laptop GPU

The run used Windows, Python 3.13, PyTorch 2.6.0+cu126 and Torchvision 0.21.0. All models ran one at a time in FP32, batch one. Each profile includes 155 calls with preprocessing and CPU readback. The ImageNet encoders use the checkpoint normalization and pooled features before classification. The first five warmup calls per crop encoder are excluded.

| Extractor | Dimensions | Median ms | p95 ms | Peak PyTorch allocation |
|---|---:|---:|---:|---:|
| Color histogram | 64 | 0.30 | 0.81 | CPU |
| SSDLite detection + pooling | 672 | 58.19 | 77.78 | 33.77 MiB |
| MobileNetV3 Small | 576 | 12.46 | 23.31 | 6.13 MiB |
| ShuffleNetV2 0.5× | 1024 | 13.40 | 15.00 | 4.30 MiB |

SSDLite timing includes a whole detector call, while the two crop models need a previously localized box for every object. The hybrid combines square-root weighted color and detector features using weights 0.35 and 0.65. Peak allocated memory excludes driver reservations. The measurements do not establish live throughput.
