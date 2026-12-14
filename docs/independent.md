# Milestone 24 — Independent identity validation

**Decision. Keep immediate assignment as the default.** Deferral recovered two additional 12-frame returns of the same snowboard but lost short-window coverage and introduced false links in controlled same-class trials. Neither mode demonstrated reliable general object identification.

## Frozen comparison

The runner checks the source package and calibration against the Milestone 23 restart manifest before loading SSDLite. It writes the input digests, prior study records, archive hash, source windows, settings and decision rule to a new manifest before predictions. The only difference between the two memory configurations is `defer_identity`. Both use adaptive appearance, calibrated robust memory, the fast CPU cache and a two-hour search horizon. The rule requires extra correct detector returns without lost pair coverage, new false links or reduced linked frames in any condition. A regression in correct returns also blocks promotion.

The local archive is the existing DAVIS 2017 TrainVal 480p file described in the [dataset protocol](scientific_evaluation.md). The 12 sequences are disjoint by name and available sequence hashes from prior project splits and manifests checked by the runner. Targets were chosen from first-frame annotations before inference. This is independence from earlier PerceptLoop experiments. It is not a claim about detector pretraining or independence between observations of one target. These clips are now evaluation data and should stay out of future training and tuning.

| Source | Target and DAVIS palette IDs |
| --- | --- |
| dogs-scale | dog 1, 2 |
| classic-car | car 3 |
| kid-football | sports ball 2 |
| longboard | backpack 1 |
| schoolgirls | backpack 4, 6 |
| miami-surf | surfboard 2, 4, 6 |
| surf | surfboard 1 |
| skate-park | skateboard 2 |
| snowboard | snowboard 1 |
| tennis | tennis racket 2 |
| pigs | pig 1, 2, 3 in box controls only |
| gold-fish | fish 1 through 5 in box controls only |

## Protocol

Each reference uses the first 16 frames. The database is closed and reopened. Each query starts from its own in-memory backup of that reference with a simulated one-hour wall-clock gap. Two disjoint query windows start halfway through the clip and 12 frames before the end. Score the first 2, 6 and 12 frames of each causal replay at 24 fps. These prefixes overlap and share evidence. Do not pool them as independent trials.

Every annotated instance is paired with itself and each other selected instance of the same class in both directions. Different instance IDs within a scene and distinct clips of that class are treated as different objects. No person is an identity target. The experiment has three conditions.

1. **Detector** uses 400 fixed full-frame SSDLite calls over 10 clips with 14 targets. The two policies share detections and use the production tracker. Ground truth only scores observed tracks after each update. Matching is one-to-one by descending IoU at a minimum of 0.5 with the correct class. Multiple objects can coexist in the reference scene.
2. **Strong boxes** uses annotated boxes for 22 isolated targets with preconfirmed tracks and synthetic confidence 0.95. This diagnostic bypasses the detector and tracker and supplies no deep features. Boxes include background. The matching rules still apply.
3. **Weak start** uses the same boxes with confidence 0.50 on the first two query frames and 0.95 thereafter. This deliberately stresses the deferral rule. Its frequencies are artificial.

The reference ID is the last linked target observation. Score the first query ID and separately check whether a false link occurs at any later observation. A missing reference, absent matching measurement or unassigned query is unsupported. Unsupported negatives do not count as correct rejections. Frame coverage counts linked target observations over visible target observations, weighted by the ordered pair list. Assignment delay measures source time from the first query frame until any ID is assigned. Paired delay change uses only pairs supported by both policies. This offline experiment does not measure live latency.

## Measured results

The local run used Windows 11, Python 3.13.2, Torch 2.6.0+cu126, Torchvision 0.21.0 and an RTX 500 Ada Laptop GPU with 4,094 MiB, batch one and FP32. Every detector row contains 28 attempted positive and 40 attempted negative pairs. Each box row contains 44 attempted positives and 92 attempted negatives. Correct and false counts below use only supported pairs as denominators. A dash means no supported negatives.

| Condition | Frames | Policy | Correct | False | Unsupported | Linked / visible | Median assignment ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Detector | 2 | Immediate | 1/7 | 0/4 | 57 | 15/98 | 41.7 |
| Detector | 2 | Deferred | 1/1 | — | 67 | 5/98 | 41.7 |
| Detector | 6 | Immediate | 1/7 | 0/4 | 57 | 77/298 | 41.7 |
| Detector | 6 | Deferred | 2/7 | 0/4 | 57 | 49/298 | 166.7 |
| Detector | 12 | Immediate | 1/8 | 0/4 | 56 | 176/582 | 41.7 |
| Detector | 12 | Deferred | 3/8 | 0/4 | 56 | 147/582 | 166.7 |
| Strong boxes | 12 | Immediate | 12/40 | 6/80 | 16 | 1,398/1,398 | 0 |
| Strong boxes | 12 | Deferred | 12/40 | 9/80 | 16 | 1,259/1,398 | 0 |
| Weak start | 12 | Immediate | 0/40 | 0/80 | 16 | 1,398/1,398 | 0 |
| Weak start | 12 | Deferred | 12/40 | 9/80 | 16 | 1,072/1,398 | 125 |

The 12-frame detector test lacked a reference ID on 52 of 68 pairs and a query measurement on four more. All four supported negatives came from two dogs. The two added correct links were the snowboard in both windows. The median paired assignment delay increased by 125 ms on the 12 shared supported pairs. At two frames, 10 pairs lost support. The three extra strong-box false links at 12 frames involved different pigs. The weak-start condition also produced a dog-to-dog false link. Controlled outcomes do not estimate field error rates. They demonstrate that later evidence can support the wrong identity.

## Reproduce

From the project directory, with the local archive, checkpoint, prior manifests and calibration available, choose a fresh ignored run directory.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/independent.py runs/independent-repeat --device cuda
& $py scripts/independent_report.py runs/independent-repeat
```

Open `runs/independent-repeat/report.html` locally. Its filters expose all three conditions, all query lengths and individual outcomes. Raw JSON, hashes and a summary stay in the run directory. Extracted images, masks and test databases are temporary. To repeat on CPU, use `--device cpu` with a different directory. The report checks source and calibration hashes, paired case membership and scoring consistency before rendering.
