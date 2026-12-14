# Appearance gallery · Milestone 11

**Recommendation.** Keep the original matcher as the default. On the extended test, four slots tied one slot with both descriptors. The original color baseline recovered the most returns. A scripted restart test demonstrates a case where retaining an earlier view helps, but the natural clips do not establish an advantage for four slots.

## Try it locally

The gallery is optional. This PowerShell example uses the experimental hybrid cutoff chosen on the calibration clips. Use a separate database for each physical scene and appearance mode.

```powershell
Set-Location -LiteralPath 'C:\Users\shote\Documents\PerceptLoop'
New-Item -ItemType Directory -Force private | Out-Null
$pl = '.\.venv\Scripts\perceptloop.exe'
& $pl run --source webcam --policy resource --budget-hz 6 --async-inference --flow --appearance hybrid --gallery-size 4 --gallery-threshold 0.92 --long-reid-hours 2 --db private/room-hybrid.sqlite --warmup 5
& $pl scene --db private/room-hybrid.sqlite --kind long_return --limit 20
```

Press Q or Esc to end capture. Repeat the run against the same file to try cross-session matching. Without an explicit database, samples stay in memory. Long-gap matching is separately enabled by long_reid_hours. Gallery size defaults to zero and accepts 0–8. The long-gap cutoff defaults to 0.96 and accepts 0.8–1. Scores do not estimate the probability of identity.

## Storage and matching

Only confirmed, measured, non-person observations with usable descriptors and confidence at least 0.65 can update the gallery. An uncertain or newly proposed return does not train its own match. Later confirmed observations can update it. Near-duplicates with cosine similarity at least 0.97 merge using a normalized confidence-weighted mean. Support saturates at eight. Views below 0.45 similarity to all samples are rejected. Intermediate views occupy free slots or replace a sample selected by confidence, support and elapsed retention fraction.

Each candidate receives the highest similarity among its prototypes, reduced by 0.12 times one minus the lower of the query and prototype confidence. Long-gap gallery matching requires three stored object hits, query confidence at least 0.65 and a 0.12 margin over a second object. Short-gap gallery matching uses the same adjusted score with the existing 0.90 cutoff and 0.08 margin. Descriptors without gallery samples follow the original rules. A return remains tentative. Repeated observations of an incorrect association can still reinforce it.

Samples expire individually using wall time and the configured retention period. Merging renews a prototype. Expired samples are excluded immediately and purged on the writer's housekeeping schedule. Forgetting, expiring or evicting an object cascades to its samples. Reducing the positive slot limit removes slots outside the new range on writer startup. Zero disables gallery use and leaves existing samples subject to expiry and deletion. SQLite files are local, unencrypted and may retain allocated space. No raw image, crop or person descriptor is stored. One slot takes 256 bytes for color or 2,944 bytes for hybrid, excluding database overhead and the separate latest descriptor.

## Reproduction

Use the [detector setup](../README.md) and local DAVIS data from the earlier studies. The scripts reject existing run directories. The report checks input hashes, thresholds and trial ordering before joining runs.

```powershell
$python = '.\.venv\Scripts\python.exe'
$run = 'runs/gallery-repeat'
& $python scripts/gallery_study.py $run
& $python scripts/gallery_study.py "$run/extended" --extended
& $python scripts/gallery_report.py $run
Start-Process "$run/report.html"
```

The Windows run used an RTX 500 Ada 4 GB with SSDLite320 FP32. Every matcher used the same detections in each comparison. Reference databases were closed and reopened read-only, then copied to fresh in-memory SQLite sessions for each query. The processing clock advanced by a simulated hour. The two windows came from the same clip for positives and distinct same-class clips for distractors. This checks restart behavior and an imposed time gap. Real hour-long changes were not observed.

The short reference contains six frames starting one quarter into each sequence. Extended enrollment uses the first half, capped at 30 frames. All queries use six frames starting three quarters through. The scoring target is the last reference and first query measurement of the configured class with mask-box IoU at least 0.5. Object IDs are compared only after association. Multiple pairs reuse clips and are correlated. Some clips also appeared in earlier milestones.

Eight calibration clips were disjoint from the 16 evaluation clips. The four-slot matcher tested 0.80, 0.84, 0.88, 0.92 and 0.96. Selection minimizes false merges, then maximizes returns, then favors the highest cutoff. Four calibration returns and four distractor pairs had coverage. Cutoffs were 0.96 for color and 0.92 for hybrid in both runs. The same threshold was applied to one and four slots. The original matcher retains its original confidence and similarity gates.

| Appearance | Matcher | Short returns / 16 | Extended returns / 16 | Extended prototype KiB |
|---|---|---:|---:|---:|
| Color | Original | 1 | 4 | 0 |
| Color | One slot | 1 | 2 | 6.25 |
| Color | Four slots | 1 | 2 | 9.00 |
| Hybrid | Original | 0 | 0 | 0 |
| Hybrid | One slot | 1 | 3 | 71.88 |
| Hybrid | Four slots | 1 | 3 | 166.75 |

The short test covered 9/16 returns and the extended test covered 12/16. Both covered 10/14 ordered distractor pairs. No false merges were observed among covered test negatives. The remaining four negatives provide no evidence about rejection. Extra storage totals include only prototype payloads across the reference databases. The hybrid change versus the original includes altered confidence and threshold rules. It cannot be attributed to multiple views alone.
