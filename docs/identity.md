# Milestone 18 · Identity recovery and robust visual memory

**Robust memory is experimental.** It recovered one additional correct identity on each of two replay sets. All previously correct returns remained linked. These clips have been studied before, and the main panel informed the design.

## Restart results

Each comparison reused the [Milestone 17 heuristic](crop_selection.md) crop coordinates and input windows. Both arms share the same SSDLite detections and eagerly pooled features. The baseline had to reproduce each previous pair outcome. Each query saw a fresh copy of the reopened reference database. Both modes used adaptive appearance, the same [calibration file](confidence.md), a simulated one-hour gap and a two-hour horizon. The evaluator uses the last qualifying enrollment ID and first qualifying query ID, with mask-box IoU at least 0.5. Annotations only enter scoring.

| Set | Covered | Baseline returns | With history | False links in each mode |
|---|---:|---:|---:|---:|
| Main panel | 33 / 54 | 4 / 14 | 5 / 14 | 0 / 19 |
| Separate clips | 6 / 9 | 2 / 6 | 3 / 6 | No negative trials |

The main panel recovered car-shadow against itself. Its final view scored 0.9571. Two stored views scored 0.9622 and 0.9571. The car-shadow to car-roundabout distractor still received a calibration veto. On the separate clips, horsejump-low rose from 0.9294 for its final view to 0.9655 and 0.9632 for the two strongest views. No other evaluated pair changed link status. The memory counters also include other tracks in the scene.

The experiment measured neither real hour-long appearance changes nor live identity accuracy. Selecting the best of multiple views changes the score distribution. The existing calibration remains a veto. Its estimates have not been recalibrated for this selection rule. Nineteen covered negatives provide limited evidence about rare false links.

## The ten original misses

The report assigns one diagnostic per covered missed return using saved reference state and the first qualifying query. Several obstacles can coincide. A low similarity can reflect localization error, lighting, background or viewpoint. It does not identify a physical cause.

| Evidence | Count | Clips |
|---|---:|---|
| Final color similarity below 0.96 | 5 | car-shadow, motocross-jump, motocross-bumps, mallard-fly, horsejump-high |
| Fewer than three reference hits | 3 | mbike-trick, drift-straight, cat-girl |
| Low query confidence | 1 | blackswan |
| Competing identity | 1 | scooter-black |

The scooter-black target scored 0.9825, but another reference scored 0.9736. Both modes abstained. The extra history recovers car-shadow without lowering the threshold. Weak queries and one-hit enrollment records remain unresolved.

## Cost and retention

Each additional descriptor is a 64-float color histogram. The cap of 16 views adds up to 4,096 vector bytes per object, excluding SQLite rows, indexes and other memory. Main-panel reference databases held 232 views totaling 59,392 vector bytes. The separate clips held 126 totaling 32,256 bytes. No raw image or crop is persisted.

The synthetic stress check supplies one unmatched high-confidence arrival, a full history for every same-class object and an in-memory SQLite database. Each arm starts from a copy of the same state. Twelve timed repetitions after one warmup alternate execution order. Timings include tracking-to-memory association and writes. They exclude detector execution, tracking itself and database setup.

| Objects | Baseline median ms | History median ms | History p95 ms |
|---:|---:|---:|---:|
| 1 | 0.30 | 0.42 | 0.58 |
| 32 | 0.68 | 3.06 | 3.44 |
| 128 | 1.17 | 10.90 | 12.87 |
| 512 | 4.90 | 37.96 | 53.94 |

A large same-class search can exceed a 30 fps frame interval on its own. The cost grows with the number of eligible objects and arrivals. The fallback runs on the main CPU thread even in asynchronous detector mode.

## Local use

From the repository directory, use the existing virtual environment, detector weights and confidence file. This command explicitly opts into local persistence. Use a separate database per scene.

```powershell
New-Item -ItemType Directory -Force private | Out-Null
$py = '.\.venv\Scripts\python.exe'
& $py -m perceptloop run --source webcam --policy resource --async-inference --selective-recovery --appearance adaptive --match-calibration runs/confidence14/calibration.json --long-reid-hours 2 --robust-memory --db private/room18.sqlite
& $py -m perceptloop recall --db private/room18.sqlite --history --limit 20
```

Omit `--db` for temporary memory. The command-line flag corresponds to YAML `robust_memory: true`. See the [architecture](architecture.md#robust-visual-memory) for evidence fields and expiry.

## Reproduce

Use the local DAVIS data, checkpoint and completed Milestone 17 outputs. Choose a fresh directory. The study inherits the original device. It accepts `--prior`, `--calibration` and `--data` for custom locations.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/identity_study.py runs/identity-repeat
& $py scripts/identity_cost.py runs/identity-repeat
& $py scripts/identity_report.py runs/identity-repeat
```

The measured setup used Windows 11, Python 3.13.2, Torch 2.6.0+cu126, Torchvision 0.21.0 and an RTX 500 Ada Laptop GPU with 4,094 MiB. Detection ran in FP32 with batch one. All study databases were temporary. No webcam or personal database was used.
