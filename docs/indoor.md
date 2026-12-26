# Evaluation on indoor video

This compares detectors and tracking options on the kind of scene that object memory is meant for: everyday objects filmed indoors. The camera is fixed except where a [moving one](#moving-camera) is named.

**For memory and narration, use `--keep-confidence 0.1 --fixed-camera`, with RF-DETR Medium (`--backend rfdetr-m`) on an NVIDIA GPU and YOLOX-S on a CPU.** RF-DETR finds 60% of the labelled boxes and YOLOX-S 40%. RF-DETR is [too slow for real time on a CPU](benchmarking.md#real-time-with-larger-models).

Compared with SSDLite without that option, the default setup until 0.2.0, YOLOX-S with `--keep-confidence 0.1` finds more than twice as many labelled objects, splits each one into fewer identities and writes 30% fewer narration lines.

## Results

100 videos, 40 minutes, 71,268 frames and 11,667 labelled boxes. Every setup uses `--policy memory` with a database and narration, a threshold of 0.4 and the default input size.

| Setup | Labelled boxes found | Tracks that match a label | Memory IDs per object | Time under the main memory ID | Narration lines per minute |
|---|---|---|---|---|---|
| SSDLite (default until 0.2.0) | 16.5% | 75.4% | 2.9 | 67.0% | 211 |
| SSDLite, `--keep-confidence 0.1` | 22.4% | 65.9% | 1.9 | 81.0% | 87 |
| YOLOX-S (default since 0.3.0) | 33.5% | 74.8% | 2.5 | 74.5% | 299 |
| YOLOX-S, `--keep-confidence 0.1` | 39.7% | 69.5% | 2.0 | 80.1% | 147 |

- **YOLOX-S finds about twice as many objects as SSDLite**, with a similar share of matching tracks. The 95% interval for the gain is 14 to 20 points without the option and 14 to 21 with it. It writes more lines because it follows more objects.
- **`--keep-confidence 0.1` halves the narration or better and keeps identities together.** The cost is a lower share of matching tracks: 3 to 7 points lower with YOLOX-S and 7 to 12 with SSDLite.
- **There is much room to improve.** The best setup in this table still misses 60% of the labelled boxes and gives an object two memory IDs on average. 147 lines per minute is too many to read as they appear. The next sections improve on all three.

YOLOX-S became the default detector in 0.3.0. `--keep-confidence` is still off by default because it turns tracking on and lowers the share of matching tracks, so add it for memory and narration.

## Narration and fixed cameras

The table above was measured with release 0.3.0. On other videos of the same dataset, 57% of its narration lines said that something had disappeared, usually twice for one disappearance. 41% of the new identities went to an object of the same class in the same place as one lost shortly before. Two changes address this. Narration now waits until a change has lasted two seconds (`--narrate-after`), and `--fixed-camera` lets an object that comes back to the same place within 30 seconds keep its identity.

The same 100 videos, YOLOX-S with `--keep-confidence 0.1`:

| | 0.3.0 | Two-second wait | Wait and `--fixed-camera` |
|---|---|---|---|
| Narration lines per minute | 147 | 41 | 36 |
| Memory IDs per object | 2.0 | 2.0 | 1.4 |
| Time under the main memory ID | 80.1% | 80.1% | 90.0% |
| Memory IDs that cover two labelled objects | 1.7% | 1.7% | 2.4% |
| Steadily found objects that are announced | 100% | 100% | 100% |

- **The wait removes 72% of the lines.** The 95% interval is 92 to 122 fewer lines per minute. Objects or gaps shorter than two seconds are no longer mentioned, and lines appear two seconds late.
- **`--fixed-camera` lowers the IDs per object by 0.4 to 0.7** (95% interval). Joining two different objects by mistake may become slightly more common. The interval for that change is −0.1 to 1.8 points.
- An object counts as steadily found when it was matched in at least three labelled frames, about three seconds. Boxes found and matching tracks do not change.

The settings were chosen on 100 other videos, drawn from the same dataset with `fetch --exclude`. There, a wait of three seconds left 6% of the steadily found objects unannounced, against 2% for two seconds. Accepting a box overlap of 0.3 instead of 0.5 for `--fixed-camera` raised wrongly joined IDs from 2.9% to 5.4%. The 100 videos in the table were run once, with the settings fixed.

## Larger models and inputs

The same 100 videos with release 0.4.0, `--keep-confidence 0.1 --fixed-camera`, a threshold of 0.4 and the default input size:

| | YOLOX-S | YOLOX-M | YOLOX-L |
|---|---|---|---|
| Labelled boxes found | 39.7% | 44.9% | 48.4% |
| Tracks that match a label | 69.5% | 66.3% | 67.9% |
| Memory IDs per object | 1.4 | 1.5 | 1.5 |
| Time under the main memory ID | 90.0% | 88.7% | 89.2% |
| Memory IDs that cover two labelled objects | 2.4% | 1.8% | 2.4% |
| Steadily found objects that are announced | 100% | 99.3% | 98.7% |
| Narration lines per minute | 36 | 42 | 45 |

- **YOLOX-L finds 5 to 12 points more of the labelled boxes than YOLOX-S** (95% interval) and 2 to 5 more than YOLOX-M. It writes 5 to 13 more lines per minute.
- The share of matching tracks shows no clear change: the interval for YOLOX-L against YOLOX-S is −5 to 2 points.
- YOLOX-L still misses about half of the labelled boxes.

YOLOX-L was chosen on the 100 tuning videos. The 100 videos in the table were run once, with the settings fixed.

**On the tuning videos, larger inputs brought little or no gain.** This is the detector alone at a threshold of 0.4, on 10,260 labelled boxes. Each cell shows boxes found, then average precision at an IoU of 0.5:

| Longer side of the input | YOLOX-S | YOLOX-M | YOLOX-L |
|---|---|---|---|
| 640 (default) | 33.8%, 45.8 | 44.0%, 49.8 | 47.9%, 52.6 |
| 960 | 36.5%, 46.0 | 44.7%, 50.0 | 48.6%, 52.0 |
| 1280 | 34.8%, 44.0 | 44.1%, 48.3 | 47.7%, 51.4 |
| 1920 | 30.6%, 37.6 | 40.9%, 45.5 | 43.4%, 47.1 |

An input of 960 finds up to 3 points more boxes with about the same average precision, and larger ones do worse. Larger inputs find more small objects, such as cutlery, but lose large ones. A lower threshold of 0.3 finds 2 points more with YOLOX-L in the full pipeline. In exchange, the share of matching tracks falls by 2 points and narration grows by 5 lines per minute, so the default stays at 0.4.

Almost half (46%) of the boxes that YOLOX-L misses on the tuning videos get no useful detection, even at a score of 0.02. Changing the threshold cannot recover those.

## RF-DETR

[RF-DETR](https://github.com/roboflow/rf-detr) is a newer detector by Roboflow. It ran on the same 100 videos with the same settings as YOLOX in the section above:

| | YOLOX-S | YOLOX-L | RF-DETR Medium | RF-DETR Large |
|---|---|---|---|---|
| Labelled boxes found | 39.7% | 48.4% | 59.7% | 60.7% |
| Tracks that match a label | 69.5% | 67.9% | 69.1% | 68.3% |
| Memory IDs per object | 1.4 | 1.5 | 1.7 | 1.7 |
| Time under the main memory ID | 90.0% | 89.2% | 86.3% | 85.8% |
| Memory IDs that cover two labelled objects | 2.4% | 2.4% | 2.5% | 2.3% |
| Steadily found objects that are announced | 100% | 98.7% | 99.1% | 99.4% |
| Narration lines per minute | 36 | 45 | 49 | 49 |

- **RF-DETR Medium finds 9 to 14 points more of the labelled boxes than YOLOX-L** (95% interval) and 16 to 24 more than YOLOX-S. The share of matching tracks shows no clear change.
- **It splits objects into more identities**: 0.1 to 0.3 more memory IDs per object than YOLOX-L. The [next section](#fewer-identities-per-object) reduces this.
- **RF-DETR Large is not clearly better than Medium.** The interval for boxes found is −0.5 to 2.6 points, and Large is slower. PerceptLoop therefore offers only Medium.

The settings were fixed on the tuning videos, and each model ran once on the 100 videos in the table. On the tuning videos, the detector alone at a threshold of 0.4:

| | YOLOX-L | RF-DETR Medium | RF-DETR Large |
|---|---|---|---|
| Boxes found | 47.9% | 56.3% | 58.3% |
| Precision | 74.5% | 77.6% | 78.2% |
| Average precision at an IoU of 0.5 | 52.6 | 63.5 | 65.2 |
| Boxes with no useful detection, even at a score of 0.02 | 23.9% | 10.5% | 10.3% |

With RF-DETR Large in the full pipeline, a threshold of 0.3 found 4 points more boxes, but the share of matching tracks fell by 9 points and narration grew by 24 lines per minute. `--keep-confidence 0.2` instead of 0.1 lost 2 points of boxes and gained 3 points of matching tracks.

**Scores vary slightly between GPUs.** ONNX Runtime uses TF32, a faster reduced-precision mode, on NVIDIA GPUs that have it. RF-DETR is sensitive to rounding there: an input change of 0.0000002 moved scores by up to 0.02. On the tuning videos TF32 changed the average precision by at most 0.1. Without TF32, the detections match Roboflow's own code for 604 of 606 detections on 12 frames.

## Fewer identities per object

The tables above were measured up to release 0.5.0. On the tuning videos with RF-DETR Medium, 35% of the extra identities began while the first one was still being tracked, often because the detector had put two boxes on one object. Another 44% followed a track that had been lost for less than two seconds, mostly while the object moved. Two rules in object memory address this:

- **A track that covers an object with an identity gets no identity of its own.** This applies when both have the same class and their boxes overlap by an IoU of at least 0.5, or 80% of the smaller box lies inside the other. If the first track ends, the second continues its identity. The rule is always on.
- **With `--fixed-camera`, an object lost for up to two seconds may have moved** by up to its own size and keeps its identity. When two lost objects are about equally near, neither is chosen.

The same 100 videos, `--keep-confidence 0.1 --fixed-camera`:

| | YOLOX-S, 0.5.0 | YOLOX-S, 0.6.0 | RF-DETR Medium, 0.5.0 | RF-DETR Medium, 0.6.0 |
|---|---|---|---|---|
| Memory IDs per object | 1.41 | 1.26 | 1.69 | 1.38 |
| Time under the main memory ID | 90.0% | 94.0% | 86.3% | 92.3% |
| Memory IDs that cover two labelled objects | 2.4% | 2.7% | 2.5% | 2.9% |
| Steadily found objects that are announced | 100% | 100% | 99.1% | 99.4% |
| Narration lines per minute | 36 | 33 | 49 | 41 |

- **RF-DETR gives each object 0.24 to 0.37 fewer IDs** (95% interval), YOLOX-S 0.08 to 0.21 fewer.
- Boxes found and matching tracks do not change.
- Wrongly joined IDs may become slightly more common. The interval for that change is −0.6 to 1.5 points with RF-DETR and −0.4 to 1.1 with YOLOX-S.

The settings were chosen on the 100 tuning videos, and the 100 videos in the table were run once. On the tuning videos, allowing five seconds instead of two brought no fewer IDs and raised wrongly joined IDs from 3.7% to 4.6%. Without `--fixed-camera`, only the first rule applies, and with YOLOX-S it lowered the IDs per object from 2.15 to 2.11.

## Returning objects

In release 0.6.0, an object that was lost and came back often got a new ID, above all without `--fixed-camera`. On the tuning videos there were three main reasons. Memory compared only the last view, which is often a partly hidden one. It skipped objects whose last sighting was unsure, which is common with `--keep-confidence`. And an ID could still be held by a track that no longer saw the object. Since release 0.7.0, memory keeps up to 16 views per object while the program runs and lets a new track take over from one that lost sight.

**Release 0.7.0 mixed up objects in busy scenes.** It compared only colors, so in traffic a new car often got the ID of another one. It was tested only on the fixed-camera videos below, which rarely show many similar objects. Release 0.7.1 also looked at the place, the size and the number of similar objects. Release 0.8.0 weighs looks against a place that is [corrected for camera motion](#places-corrected-for-camera-motion). The [rules](object_memory.md#contract) need no option.

All comparisons use `--keep-confidence 0.1` and identical detections for the releases compared. A mixed ID covers two labelled objects.

### Fixed camera

The same 100 videos as above. Without `--fixed-camera`:

| | Release | IDs per object | Time under the main ID | Mixed IDs | Narration lines per minute |
|---|---|---|---|---|---|
| YOLOX-S | 0.6.0 | 1.89 | 82.0% | 8 of 508 | 39 |
| | 0.7.0 | 1.27 | 93.2% | 9 of 337 | 33 |
| | 0.7.1 | 1.31 | 92.6% | 8 of 349 | 33 |
| RF-DETR Medium | 0.6.0 | 1.88 | 84.2% | 11 of 671 | 48 |
| | 0.7.0 | 1.37 | 92.0% | 13 of 483 | 41 |
| | 0.7.1 | 1.43 | 90.6% | 10 of 505 | 41 |

With `--fixed-camera`:

| | Release | IDs per object | Time under the main ID | Mixed IDs | Narration lines per minute |
|---|---|---|---|---|---|
| YOLOX-S | 0.6.0 | 1.26 | 94.0% | 9 of 335 | 33 |
| | 0.7.0 | 1.19 | 95.2% | 10 of 314 | 32 |
| | 0.7.1 | 1.21 | 95.0% | 9 of 320 | 32 |
| RF-DETR Medium | 0.6.0 | 1.38 | 92.3% | 14 of 485 | 41 |
| | 0.7.0 | 1.26 | 94.2% | 14 of 443 | 39 |
| | 0.7.1 | 1.30 | 93.6% | 11 of 460 | 40 |

Compared with 0.6.0, release 0.7.1 gives each object 0.36 to 0.58 fewer IDs with RF-DETR (95% interval) and 0.41 to 0.77 fewer with YOLOX-S, or 0.04 to 0.13 and 0.02 to 0.09 fewer with `--fixed-camera`. About as many IDs are mixed. Because there are fewer IDs in total, their share rises by 0.0 to 1.6 points with YOLOX-S without `--fixed-camera`. Otherwise there is no clear change.

### Moving camera

100 other videos of the same dataset, 38 minutes, in which the camera moves:

| | Release | IDs per object | Time under the main ID | Mixed IDs | Narration lines per minute |
|---|---|---|---|---|---|
| YOLOX-S | 0.6.0 | 2.45 | 70.9% | 10 of 787 | 54 |
| | 0.7.0 | 1.43 | 87.7% | 26 of 434 | 47 |
| | 0.7.1 | 1.56 | 85.8% | 20 of 488 | 48 |
| RF-DETR Medium | 0.6.0 | 2.57 | 71.1% | 34 of 1039 | 81 |
| | 0.7.0 | 1.60 | 84.9% | 40 of 622 | 70 |
| | 0.7.1 | 1.78 | 82.8% | 40 of 700 | 71 |

- **Objects keep their ID much more often than in 0.6.0.** The 95% interval is 0.73 to 1.06 fewer IDs per object with YOLOX-S and 0.62 to 1.00 with RF-DETR.
- **More IDs are mixed than in 0.6.0.** Their share rises by 1.3 to 4.8 points with YOLOX-S and 0.7 to 4.3 with RF-DETR. Against 0.7.0 it falls with YOLOX-S. With RF-DETR there is no clear change.

### Traffic

Nine held-out [KITTI](kitti.md) sequences filmed from a driving car, 170 labelled vehicles found with RF-DETR and 146 with YOLOX-S at `--input 1248x384`. An ID counts for a vehicle after three matching frames.

| | Release | IDs per vehicle | Mixed IDs |
|---|---|---|---|
| YOLOX-S | 0.6.0 | 1.25 | 11 of 171 (6%) |
| | 0.7.0 | 1.19 | 32 of 115 (28%) |
| | 0.7.1 | 1.22 | 14 of 163 (9%) |
| RF-DETR Medium | 0.6.0 | 1.39 | 12 of 223 (5%) |
| | 0.7.0 | 1.22 | 41 of 152 (27%) |
| | 0.7.1 | 1.27 | 11 of 205 (5%) |

Release 0.7.1 brings the mixed IDs back to about the level of 0.6.0. Nine sequences are too few to rule out a small difference: the 95% interval is −2.5 to 3.9 points with RF-DETR and −0.8 to 6.0 with YOLOX-S.

### Places corrected for camera motion

Release 0.7.1 compared places in image coordinates, so a moving camera made them useless. Release 0.8.0 [estimates the camera motion](architecture.md#camera-motion) and moves the places of lost objects and the predictions of the tracker along with it. On the tuning videos, the share of labelled boxes more than one size away from their predicted place after two seconds fell from 15% to 6% indoors with a moving camera, and from 49% to 23% in traffic. With a fixed camera it stayed at 4%.

A place that can be trusted turned out to say more than colors, above all in traffic. One score of looks, distance and the number of similar objects therefore replaces the separate limits of 0.7.1.

IDs per object, or per vehicle in traffic:

| | YOLOX-S, 0.7.1 | 0.8.0 | 95% interval of the change | RF-DETR Medium, 0.7.1 | 0.8.0 | 95% interval of the change |
|---|---|---|---|---|---|---|
| Moving camera, 200 new videos | 1.56 | 1.31 | −0.29 to −0.20 | 1.75 | 1.50 | −0.31 to −0.19 |
| Fixed camera | 1.31 | 1.18 | −0.18 to −0.09 | 1.43 | 1.27 | −0.22 to −0.09 |
| Fixed camera with `--fixed-camera` | 1.21 | 1.16 | −0.08 to −0.02 | 1.30 | 1.21 | −0.13 to −0.05 |
| Traffic | 1.22 | 1.19 | −0.12 to 0.01 | 1.27 | 1.28 | −0.07 to 0.15 |

Mixed IDs:

| | YOLOX-S, 0.7.1 | 0.8.0 | Change of the share in points | RF-DETR Medium, 0.7.1 | 0.8.0 | Change of the share in points |
|---|---|---|---|---|---|---|
| Moving camera, 200 new videos | 65 of 949 | 66 of 783 | −0.1 to 3.1 | 88 of 1478 | 92 of 1244 | 0.2 to 2.7 |
| Fixed camera | 8 of 349 | 11 of 312 | −0.1 to 2.8 | 10 of 505 | 12 of 446 | −0.1 to 1.7 |
| Fixed camera with `--fixed-camera` | 9 of 320 | 10 of 306 | −0.6 to 1.8 | 11 of 460 | 14 of 424 | 0.1 to 1.9 |
| Traffic | 14 of 163 | 10 of 164 | −9.5 to 2.2 | 11 of 205 | 7 of 210 | −6.2 to 1.0 |

- **Objects keep their ID more often indoors**, with a moving and with a fixed camera. In traffic there is no clear change.
- **Indoors, about as many IDs are mixed as before.** Because there are fewer IDs in total, their share rises slightly. With a moving camera it is well above 0.6.0, which mixed 35 of 1515 with YOLOX-S and 68 of 2233 with RF-DETR, but gave each object 2.4 and 2.6 IDs.
- **In traffic, fewer IDs were mixed**, but nine sequences are too few to be sure.
- **Many of the remaining mixed IDs arise inside a single track**: with a moving camera about half with RF-DETR and 29% with YOLOX-S. Matching in memory cannot prevent those.
- **It costs time.** The estimate takes about 4 ms per frame on several CPU cores and 6 to 7 ms on one. On the demo video at 30 FPS with RF-DETR on the A100, the median delay rose from 8.6 to 13.9 ms and the 99th percentile from 48 to 52 ms, without dropped frames. On the CPU with YOLOX-S the delay grows more, because frames also wait behind the slower detector: the median rose from 9 to 21 ms on 12 cores, without dropped frames, and from 22 to 38 ms on 4 cores, where 5% of the frames were dropped instead of 4%. `--fixed-camera` turns the estimate off.

The settings were fitted on the 100 fixed-camera tuning videos, the 100 moving-camera videos of the previous section and the 12 KITTI tuning sequences. The 200 new videos, 73 minutes, were run once with the final settings. The fixed-camera videos had been used twice before and the nine KITTI sequences once.

### Overlapping objects

Up to release 0.8.1, the tracker matched boxes by overlap alone. When an object was laid on another of its class, or passed in front of it, the track could jump over, and the ID then covered both. Since release 0.8.2, the tracker also [compares looks](architecture.md#looks-in-the-tracker) before each match.

Release 0.8.2 was compared with 0.8.1 on 400 videos that had not been used for tuning: 200 with a moving camera, 73 minutes, and 200 with a fixed one, 78 minutes. Both ran without `--fixed-camera`.

| | IDs per object, 0.8.1 | 0.8.2 | 95% interval of the change | Mixed IDs, 0.8.1 | 0.8.2 | Change of the share in points |
|---|---|---|---|---|---|---|
| Moving camera, RF-DETR Medium | 1.63 | 1.55 | −0.12 to −0.04 | 121 of 1227 | 95 of 1189 | −3.3 to −0.5 |
| Moving camera, YOLOX-S | 1.35 | 1.34 | −0.06 to 0.02 | 77 of 705 | 72 of 699 | −2.4 to 0.9 |
| Fixed camera, RF-DETR Medium | 1.27 | 1.25 | −0.04 to 0.00 | 37 of 890 | 35 of 879 | −1.3 to 0.9 |
| Fixed camera, YOLOX-S | 1.12 | 1.13 | −0.01 to 0.02 | 11 of 594 | 12 of 596 | −0.4 to 0.7 |
| **All four** | 1.37 | 1.34 | −0.05 to −0.02 | 246 of 3416 | 214 of 3363 | −1.5 to −0.2 |

- **Fewer IDs are mixed**, 6.4% instead of 7.2%. IDs that are first mixed inside a single track fall from 121 to 69. Most of the gain comes from RF-DETR with a moving camera. For each of the other three cases alone, there is no clear change.
- **Objects are not split into more IDs.** Overall there are slightly fewer.
- **Slightly fewer labelled boxes are found**, 47.3% instead of 47.5%, because a new track counts only from its second detection.
- **In traffic**, on the nine KITTI sequences used twice before, 11 instead of 17 IDs are mixed, too few to be sure. The vehicles found fall from 78.8% to 77.7%.
- **With `--fixed-camera` it did not help**, so it is off there. In a trial of the first version on the 200 fixed-camera videos, 60 instead of 52 IDs were mixed, which may be chance, and YOLOX-S gave each object 0.00 to 0.04 more IDs.
- **It costs 0.1 to 1.2 ms per frame** at the median on one core of an AMD EPYC 9334, on four example videos.

Many of the remaining mix-ups come from the detector. It often draws one box around two stacked books, or around parts of two parked cars. The labels are also exact only about once per second, so some of the jumps counted between overlapping objects may not be real.

The settings were chosen on the 200 tuning videos of the previous sections and the 12 KITTI tuning sequences, where the mixed IDs fell from 168 to 130. The 400 videos were run twice. In the first run, 207 of 3361 IDs were mixed. After it, the check was turned off for boxes that have not moved, because dimming light in the synthetic demo scene had split a television. The table shows the second run.

### Limits

- Only some objects are labelled, so mix-ups among the others do not show in the tables.
- Objects that look alike can still be mixed up, above all when a similar one appears where the first was lost.
- The settings of 0.7.1 were chosen on the 100 tuning videos and on the other 12 KITTI sequences. The videos with a moving camera and the nine KITTI sequences were run once with the final settings. The 100 fixed-camera videos had been used once before, for 0.7.0.

The per-video results are in `runs/moving-20261226/`, `runs/camera-20261226/` and `runs/overlap-20261226/`, which are not in the repository.

## Method

The data is the validation split of the [Perception Test](https://github.com/google-deepmind/perception_test) (Google DeepMind, CC BY 4.0). `scripts/indoor_eval.py` draws 100 videos at random from the 3,236 that have a fixed camera and at least three objects with a matching COCO class. No setting was tuned on them. The videos with a moving camera are drawn the same way from 592, and the 200 new ones from the other 492. The 400 videos for overlapping objects come from those left after that, 292 with a moving and 3,036 with a fixed camera.

Labels come about once per second. A track counts when it is confirmed, was seen by the latest detector call, has a matching class and overlaps the label with an IoU of at least 0.5. A glass may be a cup or a wine glass. People are left out. Intervals come from 500 resamplings of the videos.

- **Not every object is labelled**, so a track without a matching label is not always wrong. The share of matching tracks is a lower bound on precision.
- **Identities are only measured where an object was found.** Setups that find different objects are not compared on exactly the same ones.
- Narration lines are counted, not checked one by one.

## Run it

The download is about 1.4 GB. The videos stay out of the repository.

```bash
python scripts/indoor_eval.py fetch data/perception_test
python scripts/indoor_eval.py run data/perception_test runs/indoor ssdlite
python scripts/indoor_eval.py run data/perception_test runs/indoor yolox-s-keep --backend yolox-s --keep-confidence 0.1
python scripts/indoor_eval.py run data/perception_test runs/indoor fixed --backend yolox-s --keep-confidence 0.1 --fixed-camera
python scripts/indoor_eval.py run data/perception_test runs/indoor large --backend yolox-l --keep-confidence 0.1 --fixed-camera
python scripts/indoor_eval.py run data/perception_test runs/indoor rfdetr --backend rfdetr-m --keep-confidence 0.1 --fixed-camera
python scripts/indoor_eval.py score data/perception_test runs/indoor ssdlite yolox-s-keep fixed large rfdetr
python scripts/indoor_eval.py fetch data/perception_tune --exclude data/perception_test  # other videos for tuning
python scripts/indoor_eval.py fetch data/perception_moving --moving-camera
```

`--shard 0/4` runs the first of four parts, so several processes can share the work.
