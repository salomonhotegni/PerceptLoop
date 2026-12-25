# Evaluation on KITTI

This measures how well PerceptLoop detects and tracks cars and pedestrians in real driving video, using the [KITTI tracking benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php).

**Splitting each frame into tiles raises mean HOTA from 12.6 to 49.0 with the same network.** On the whole frame, SSDLite320 finds most large cars and misses almost everything small or far away. The C++ detector's `--tiles` option fixes much of that and takes 10.3 ms per frame on the A100 instead of 2.3 ms. The Python package does not have this option yet.

These are results on part of KITTI's training set. They are not benchmark submissions and cannot be ranked against the KITTI leaderboard.

## Results

Nine held-out sequences, 2,981 frames, C++ detector on the A100, C++ tracker, confidence threshold 0.4. All values are percentages except ID switches. Higher is better, except for ID switches.

| Setting | Class | HOTA | Detection (DetA) | Association (AssA) | MOTA | IDF1 | Recall | Precision | ID switches |
|---|---|---|---|---|---|---|---|---|---|
| Whole frame | Car | 18.2 | 12.4 | 27.0 | 12.6 | 22.6 | 15.3 | 86.9 | 27 |
| | Pedestrian | 6.9 | 5.4 | 9.7 | 3.0 | 9.0 | 7.2 | 73.4 | 52 |
| Tiles `4,7@0.3-0.9` | Car | 52.3 | 48.9 | 56.4 | 54.5 | 65.8 | 64.2 | 89.8 | 183 |
| | Pedestrian | 45.8 | 40.8 | 52.2 | 35.8 | 61.9 | 69.1 | 70.2 | 127 |
| Perfect detector | Car | 92.0 | 92.0 | 92.3 | 95.9 | 97.3 | 100.0 | 97.3 | 95 |
| | Pedestrian | 84.2 | 86.8 | 81.8 | 92.3 | 90.7 | 99.9 | 96.5 | 127 |

ID switches rise with tiles because many more objects are tracked. Every one of the nine sequences improves.

The perfect detector passes KITTI's own boxes to the tracker. It shows what the tracker can do under ideal conditions, not what a real detector would reach. Most of the remaining gap is therefore still in detection.

A threshold tuned on the other 12 sequences came out at 0.2 for both settings. On the held-out sequences it raises mean HOTA from 12.6 to 17.7 for the whole frame, but most pedestrian outputs are then wrong. With tiles it gives 48.6, no better than the default of 0.4.

### Tiles

`--tiles 4,7@0.3-0.9` runs the network on 12 images per frame, in one batch: the whole frame, four full-height tiles, and seven smaller ones over the band from 30% to 90% of the height. Neighbors overlap by a quarter of their width. A KITTI frame is about 1242 × 375 pixels, so shrinking all of it to 320 × 320 makes a car 40 pixels wide about 10 pixels wide. In the smallest tiles it becomes about 57 pixels wide.

This layout was chosen on the 12 tuning sequences, out of 18:

| Layout | Images per frame | Best mean HOTA on the tuning sequences |
|---|---|---|
| Whole frame | 1 | 17.8 |
| Whole frame and 2 tiles | 3 | 26.6 |
| Whole frame and 4 tiles | 5 | 34.5 |
| Whole frame and 7 small tiles | 8 | 38.5 |
| Whole frame, 4 tiles and 7 small tiles | 12 | 43.9 |
| The same plus 10 even smaller tiles | 22 | 47.5 |

These rows use the same preliminary merge rule. The final rule raised the chosen layout to 45.0, or 45.6 when missed tracks are hidden. The larger 22-image layout may score higher still. Two rules matter: drop a box that a tile edge cuts off, and drop a box that lies mostly inside a better one of the same class. Without them, the 12-image layout reached 35.4.

The band assumes a forward-facing car camera. Choose another layout for other scenes.

### What the detector finds

Share of required objects found by the detector, before tracking, by height in the image, at threshold 0.4:

| Class | Setting | 25 to 40 px | 40 to 80 px | 80 px and taller |
|---|---|---|---|---|
| Car | Whole frame | 0% | 5% | 86% |
| | Tiles | 72% | 75% | 94% |
| Pedestrian | Whole frame | 0% | 1% | 9% |
| | Tiles | 1% | 55% | 79% |

KITTI labels a person on a bicycle as a cyclist, not a pedestrian, while the COCO model reports a person. That accounts for 369 of the 739 wrong pedestrian boxes with tiles.

Average precision over all thresholds from 0.05:

| Class | IoU | Setting | Easy | Moderate | Hard |
|---|---|---|---|---|---|
| Car | 0.7 | Whole frame | 46.3 | 25.2 | 22.0 |
| | | Tiles | 91.2 | 71.1 | 62.3 |
| Pedestrian | 0.5 | Whole frame | 19.9 | 20.1 | 19.4 |
| | | Tiles | 76.6 | 67.3 | 63.7 |

### Running the detector less often

KITTI runs at 10 frames per second. Mean HOTA of the two classes at threshold 0.4 when the detector runs on every Nth frame and the tracker predicts the others:

| Detector runs on | Whole frame | Tiles | Perfect detector |
|---|---|---|---|
| Every frame | 12.6 | 49.0 | 88.1 |
| Every 2nd | 12.2 | 43.2 | 74.3 |
| Every 3rd | 10.7 | 39.3 | 67.0 |
| Every 5th | 7.7 | 31.0 | 55.6 |

Skipping costs accuracy at this frame rate, and a better detector has more to lose. Tiles on every third frame are far more accurate than the whole frame on every frame.

### C++ against PyTorch

| Check | Result |
|---|---|
| Mean HOTA over eight settings, whole frame | Within 0.05 points of PyTorch |
| Detections, A100 with TF32 off, whole frame, threshold 0.2 | Identical boxes on 180 frames of three sequences |
| Same, with tiles, threshold 0.4 | Identical boxes on 120 frames of three sequences |
| C++ tracker against Python, four configurations, threshold 0.2 | Every track identical on 1,433 frames of four sequences |

| Median detector time on the A100 | PyTorch | PyTorch, `--cuda-byte-upload` | C++ |
|---|---|---|---|
| Whole frame | 13.1–16.4 ms | 12.3–12.5 ms | 2.3 ms |
| Tiles | 144–153 ms | 141–145 ms | 10.3 ms |

The PyTorch time with tiles comes from the reference script, which runs the 12 images one after another. The C++ version sends them as one batch, so this row does not compare the two runtimes on equal terms. With tiles, C++ takes 51 ms on 8 CPU threads.

Times run from a decoded frame to final boxes. Decoding a KITTI PNG takes about another 7 ms. See [the C++ runtime](cpp_runtime.md#speed) for where the difference comes from.

## Method

- **Split.** The threshold, output rule and tile layout were chosen on 12 sequences and scored on the other 9. This is the training and validation split of KITTI MOTS. The threshold and output rule were chosen separately for each detector, to maximize the mean HOTA of the two classes over 21 settings. The test set has no public labels, and KITTI does not accept student projects or minor changes on its server.
- **Classes.** COCO `car` counts as Car and `person` as Pedestrian. All other classes are dropped after tracking.
- **Tracking rules.** [TrackEval](https://github.com/JonathonLuiten/TrackEval) 1.3.0 applies KITTI's rules. Vans, sitting people, truncated or heavily occluded objects, small unmatched boxes and unlabelled regions count neither for nor against a result.
- **Output.** The tables score every track the tracker returns, including predictions, as in the PerceptLoop overlay. The tuned setting with tiles hides tracks that are unconfirmed or were just missed. Boxes are clipped to the image.
- **Average precision.** 40 recall points and KITTI's height and occlusion limits. Truncated objects are never required, because the tracking labels give only a truncation level. These numbers are therefore not interchangeable with KITTI's object detection benchmark. The code matches pycocotools exactly at IoU 0.5 once two differences in the handling of unlabelled regions are removed, and within 0.00002 as it stands.

Sequences differ a lot: with tiles, mean HOTA ranges from 21.4 to 46.8. Nine sequences are too few to treat small differences as real.

## Run it

KITTI is published under [CC BY-NC-SA 3.0](https://www.cvlibs.net/datasets/kitti/) for academic, non-commercial use. Do not add its files to this repository. Download the left color images (15 GB) and the training labels (9 MB) of the tracking benchmark, then unpack the training part of each:

```bash
cd data/kitti
unzip -q data_tracking_image_2.zip 'training/*'
unzip -q data_tracking_label_2.zip
cd ../..
```

[Build the C++ programs and export the model](cpp_runtime.md) first. The scorer needs the separate environment from `scripts/eval-requirements.txt`. On DS4E, the C++ detector takes about 35 seconds for all sequences, or about a minute with tiles. PyTorch takes about 5 minutes and scoring a little over one.

```bash
.venv-eval/bin/python scripts/kitti_eval.py detect data/kitti runs/kitti cpp
.venv-eval/bin/python scripts/kitti_eval.py detect data/kitti runs/kitti tiles --tiles 4,7@0.3-0.9
.venv-eval/bin/python scripts/kitti_eval.py detect data/kitti runs/kitti torch --torch-python .venv-onnx/bin/python
.venv-eval/bin/python scripts/kitti_eval.py detect data/kitti runs/kitti labels --labels
.venv-eval/bin/python scripts/kitti_eval.py score data/kitti runs/kitti cpp tiles torch labels
```

`score` writes every score to `results.json` and the tracks in KITTI's result format to `tracks/`. The numbers above are from `runs/kitti-20261225/`, which is not in the repository.

## Citation

Andreas Geiger, Philip Lenz and Raquel Urtasun. "Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite." CVPR 2012.
