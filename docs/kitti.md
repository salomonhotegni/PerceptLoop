# Evaluation on KITTI

This measures how well PerceptLoop detects and tracks cars and pedestrians in real driving video, using the [KITTI tracking benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php).

**The default detector is not accurate enough for driving video.** SSDLite320 finds most large cars and misses almost everything small or far away. With a perfect detector, the same tracker scores 88 HOTA instead of 18, so the detector is the part to improve first.

These are results on part of KITTI's training set. They are not benchmark submissions and cannot be ranked against the KITTI leaderboard.

## Results

Nine held-out sequences, 2,981 frames, C++ detector on the A100 and C++ tracker. All values are percentages except ID switches. Higher is better, except for ID switches.

| Setting | Class | HOTA | Detection (DetA) | Association (AssA) | MOTA | IDF1 | Recall | Precision | ID switches |
|---|---|---|---|---|---|---|---|---|---|
| Default, threshold 0.4 | Car | 18.2 | 12.4 | 27.0 | 12.6 | 22.6 | 15.3 | 86.9 | 27 |
| | Pedestrian | 6.9 | 5.4 | 9.7 | 3.0 | 9.0 | 7.2 | 73.4 | 52 |
| Tuned, threshold 0.2 | Car | 23.3 | 16.9 | 32.3 | 13.0 | 29.7 | 22.6 | 73.4 | 106 |
| | Pedestrian | 12.1 | 15.7 | 10.2 | -20.3 | 13.5 | 25.3 | 39.4 | 220 |
| Perfect detector | Car | 92.0 | 92.0 | 92.3 | 95.9 | 97.3 | 100.0 | 97.3 | 95 |
| | Pedestrian | 84.2 | 86.8 | 81.8 | 92.3 | 90.7 | 99.9 | 96.5 | 127 |

The lower threshold raises HOTA for both classes, but most pedestrian outputs are then wrong, which is why MOTA is negative. The package default stays at 0.4.

The perfect detector passes KITTI's own boxes to the tracker. It shows what the tracker can do under ideal conditions, not what a real detector would reach.

### What the detector misses

Share of required objects found by the detector, before tracking, by height in the image:

| Class | Threshold | 25 to 40 px | 40 to 80 px | 80 px and taller |
|---|---|---|---|---|
| Car | 0.4 | 0% | 5% | 86% |
| | 0.2 | 5% | 17% | 92% |
| Pedestrian | 0.4 | 0% | 1% | 9% |
| | 0.2 | 0% | 10% | 32% |

The likely cause is input size. A KITTI frame is about 1242 × 375 pixels and SSDLite shrinks it to 320 × 320, so a pedestrian 40 pixels wide becomes about 10 pixels wide. This explanation has not been tested by changing the input.

KITTI labels a person on a bicycle as a cyclist, not a pedestrian, while the COCO model reports a person. That accounts for 155 of the 900 wrong pedestrian boxes at threshold 0.2.

Average precision over all thresholds from 0.05:

| Class | IoU | Easy | Moderate | Hard |
|---|---|---|---|---|
| Car | 0.7 | 46.3 | 25.2 | 22.0 |
| Car | 0.5 | 66.7 | 42.5 | 39.1 |
| Pedestrian | 0.5 | 19.9 | 20.1 | 19.4 |

### Running the detector less often

KITTI runs at 10 frames per second. Mean HOTA of the two classes when the detector runs on every Nth frame and the tracker predicts the others:

| Detector runs on | Default | Tuned | Perfect detector |
|---|---|---|---|
| Every frame | 12.6 | 17.7 | 88.1 |
| Every 2nd | 12.2 | 16.0 | 74.3 |
| Every 3rd | 10.7 | 15.2 | 67.0 |
| Every 5th | 7.7 | 12.9 | 55.6 |

Skipping costs accuracy at this frame rate, and a better detector has more to lose. Constant-velocity prediction is not enough for gaps of 0.2 seconds or more in these scenes.

### C++ against PyTorch

| Check | Result |
|---|---|
| Mean HOTA over the eight test settings | Within 0.05 points of PyTorch |
| C++ detector against PyTorch, A100 with TF32 off, threshold 0.2 | Identical boxes on 406 frames of three sequences |
| C++ tracker against Python, four configurations, threshold 0.2 | Every track identical on 1,433 frames of four sequences |
| Median detector time on the A100, PyTorch | 13.3–16.6 ms, or 12.1–12.6 ms with `--cuda-byte-upload` |
| Median detector time on the A100, C++ | 2.8 ms |

Times run from a decoded frame to final boxes. Decoding a KITTI PNG takes about another 7 ms. See [the C++ runtime](cpp_runtime.md#speed) for where the difference comes from.

## Method

- **Split.** The threshold and output rule were chosen on 12 sequences and scored on the other 9. This is the training and validation split of KITTI MOTS. The choice maximized the mean HOTA of the two classes over 21 settings. The test set has no public labels, and KITTI does not accept student projects or minor changes on its server.
- **Classes.** COCO `car` counts as Car and `person` as Pedestrian. All other classes are dropped after tracking.
- **Tracking rules.** [TrackEval](https://github.com/JonathonLuiten/TrackEval) 1.3.0 applies KITTI's rules. Vans, sitting people, truncated or heavily occluded objects, small unmatched boxes and unlabelled regions count neither for nor against a result.
- **Output.** Every track the tracker returns is scored, including predictions, as in the PerceptLoop overlay. Boxes are clipped to the image.
- **Average precision.** 40 recall points and KITTI's height and occlusion limits. Truncated objects are never required, because the tracking labels give only a truncation level. These numbers are therefore not interchangeable with KITTI's object detection benchmark. The code matches pycocotools exactly at IoU 0.5 once two differences in the handling of unlabelled regions are removed, and within 0.00002 as it stands.

Sequences differ a lot: with the tuned setting, mean HOTA ranges from 5.5 to 20.3. Nine sequences are too few to treat small differences as real.

## Run it

KITTI is published under [CC BY-NC-SA 3.0](https://www.cvlibs.net/datasets/kitti/) for academic, non-commercial use. Do not add its files to this repository. Download the left color images (15 GB) and the training labels (9 MB) of the tracking benchmark, then unpack the training part of each:

```bash
cd data/kitti
unzip -q data_tracking_image_2.zip 'training/*'
unzip -q data_tracking_label_2.zip
cd ../..
```

[Build the C++ programs and export the model](cpp_runtime.md) first. The scorer needs the separate environment from `scripts/eval-requirements.txt`. On DS4E, the C++ detector takes about 35 seconds for all sequences, PyTorch about 5 minutes and scoring under a minute.

```bash
.venv-eval/bin/python scripts/kitti_eval.py detect data/kitti runs/kitti cpp
.venv-eval/bin/python scripts/kitti_eval.py detect data/kitti runs/kitti torch --torch-python .venv-onnx/bin/python
.venv-eval/bin/python scripts/kitti_eval.py detect data/kitti runs/kitti labels --labels
.venv-eval/bin/python scripts/kitti_eval.py score data/kitti runs/kitti cpp torch labels
```

`score` tunes on the first name and applies that choice to all of them. It writes every score to `results.json` and the tracks in KITTI's result format to `tracks/`. The numbers above are from `runs/kitti-20261225/`, which is not in the repository.

## Citation

Andreas Geiger, Philip Lenz and Raquel Urtasun. "Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite." CVPR 2012.
