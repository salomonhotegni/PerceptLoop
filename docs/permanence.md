# Milestone 23 — Identity fragmentation and long-term object permanence

When a track receives a persistent ID, later observations usually update that ID. A weak first sighting can therefore turn one object into several stored objects across visits. In the first Milestone 22 event trace, a returning horse received a low-confidence rejection near the 0.96 calibration boundary. Several sheep arrivals started below the 0.55 descriptor threshold. Both cases created new IDs before stronger observations arrived.

The experiment gives an unresolved track a short chance to provide better evidence. Each new measurement must independently pass the existing matching checks. The experiment leaves thresholds, calibration, reserved objects and privacy rules intact. See the [decision contract](architecture.md#deferred-object-identity).

## Use the option

From the repository root with installed SSDLite weights and a local video, choose an unused trace path. Leave out the trace to avoid retaining metadata.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m perceptloop benchmark --source private/scene.avi --paced --warmup 5 --policy resource --async-inference --selective-recovery --appearance adaptive --match-calibration runs/confidence14/calibration.json --robust-memory --long-reid-hours 2 --fast-retrieval --deadline-aware --deadline-ms 200 --event-driven --defer-identity
```

Omit `--defer-identity` for the default immediate assignment. This example uses temporary memory. Only supply `--db` for an explicitly chosen scene database. An unassigned track still has its local tracking ID. A short appearance can end without an object record.

## Reproduce the comparison

Use the local DAVIS data, calibration and frozen inputs from [Milestone 18](identity.md) and [Milestone 22](delivery.md). Use fresh run directories. The two detector studies run sequentially.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/identity_study.py runs/repeat23-controls --verify-retrieval runs/identity18 --compare-deferral
& $py scripts/sustained.py runs/repeat23 --permanence-study --event-study --deadline-study 200 --seconds 75 --pairs 2
& $py scripts/permanence_report.py runs/repeat23 --controls runs/repeat23-controls
```

Open `runs/repeat23/report.html` to inspect assigned IDs by appearance, or read the aggregate `summary.json`. IDs are local to each trial. Compare consecutive IDs within the same row. The same numeric ID in different trials has no special meaning.

## Restart controls

The matched restart study shares detections and crop locations across modes. Its fast control must reproduce every saved robust result from Milestone 18. The study closes the reference database and simulates a one-hour gap before evaluating each query on a fresh copy. The first target observation linked to any persistent ID is scored. An annotated track with no ID during the query window is uncovered.

| Split | Mode | Correct / covered positives | False / covered negatives |
| --- | --- | ---: | ---: |
| Panel | Immediate | 5 / 14 | 0 / 19 |
| Panel | Deferred | 5 / 13 | 0 / 17 |
| Holdout | Immediate | 3 / 6 | No controls |
| Holdout | Deferred | 5 / 6 | No controls |

Across the 54 panel trials, deferral lost coverage on the blackswan return and both directions of the blackswan and mallard-fly distractor pair. All 17 shared covered negatives stayed separate. Across nine holdout trials, the two additional correct returns were bear and elephant. The holdout has no negative pairs. Deferral changes which observation receives an ID, and a missing ID cannot establish that the object was correctly rejected.

## Paced protocol

Both modes use event-driven delivery, worker warmup, the same 200 ms deadline, the same SQLite seed with 480 distractors and the same resource targets. Each 75-second process sees 2,250 frames. Order is immediate, deferred, deferred, immediate. Scheduling and detector work can differ. The study uses a two-second near-match interval to exercise long-gap matching. The normal default remains 30 seconds.

For each appearance of an annotated target, a persistent ID needs at least three votes and more than half of linked matches to represent the appearance. A repeat is supported only if both appearances have a majority. Count unsupported pairs and linked frames alongside agreement. A matched output requires the right class and box IoU of at least 0.5. The same clip repeats for each class, so this workload has no independent same-class negatives. The dashboard counts delays for assignments with a trace row. The final drain can affect run counters without a trace row.

## Local paced results

Windows 11, Python 3.13.2, Torch 2.6.0+cu126, Torchvision 0.21.0, SSDLite FP32 and one RTX 500 Ada Laptop GPU with 4,094 MiB. The video hash matched Milestone 22. All four source and database checks passed. There were no dropped frames. Timings are p95 milliseconds.

| Run | Same ID / supported repeats | Unsupported | Covered frames | Linked frames | Detector passes | Stale | Collection | Delivery | First corrected output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Immediate 1 | 14 / 28 | 0 | 1,814 | 1,609 | 515 | 9 | 0.319 | 182.44 | 204.46 |
| Deferred 1 | 21 / 27 | 1 | 1,882 | 1,564 | 547 | 3 | 0.177 | 153.88 | 176.85 |
| Deferred 2 | 21 / 27 | 1 | 1,900 | 1,574 | 582 | 2 | 0.167 | 146.60 | 173.57 |
| Immediate 2 | 19 / 27 | 1 | 1,905 | 1,703 | 569 | 5 | 0.191 | 150.16 | 176.96 |

Bear and boat retained their majority IDs throughout. Horse agreement rose from 0/7 and 5/7 with immediate assignment to 7/7 in each deferred trial. Sheep had zero agreements on 13 supported immediate transitions and 12 supported deferred transitions. In the first deferred trial the sheep track at output frame 539 had similarity above 0.99 but remained unresolved. Two weak observations followed. The fourth observation created a new uncertain object. High color similarity alone cannot prove identity among competing objects.

Deferred runs waited on 64 and 71 measurements. They reused four existing IDs each, created 13 and 14 new IDs after waiting and abandoned 13 and 9 pending tracks. The median source-time delay for resolved waits was 500 ms in each trial. The corresponding p95 delays were 533 and 700 ms. Across 4,500 frames per mode, the share with a linked target fell from 73.6% to 69.7%. The scheduling policy changes actual work and observation times, so these two pairs cannot establish a latency improvement or an independent recognition rate. Keep immediate assignment as the default until independent validation.
