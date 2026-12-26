# Object memory and re-entry evaluation

The optional [appearance gallery](gallery.md) adds bounded multi-view matching. It replaces the returns by views described below.

See [scene memory](scene_memory.md) for missing and recovered events, longer retrieval windows, time-scoped queries and visualization.

## Contract

Use a separate SQLite file for each physical scene or independent experiment. A file is a single identity namespace. Reusing one across unrelated sources can merge unrelated objects. One writer is supported. Without --db the memory policy uses a transient database. Other policies keep their original behavior unless given --db. Disk access is synchronous on the CPU and contributes to frame latency.

A frame flows through the scheduler, optional detector, tracker and memory in order. A **track ID** belongs to a run. An **object ID** belongs to the database. Only confirmed tracks with a current measurement contribute an observation. Neither a skipped inference nor a Kalman prediction updates last seen, confidence or the observation count. A detector miss can retire a track. The resulting track_lost event records loss of tracking evidence, not proof of disappearance. Closing a run does not imply absence. Status is the most recent recorded state and does not guarantee current visibility.

- **Working memory** holds active links and the last usable descriptor per linked track. A descriptor is a square-root normalized 64-bin BGR histogram of a 32×32 resized region. No trained embedding or extra GPU model is involved. Crops smaller than six pixels on either axis have no descriptor.
- **Returns within a session** are matched by views. While an object is seen with a confidence of at least 0.55, memory keeps up to 16 views of it, spread over the time it was seen. An object only ever seen with less keeps its last view. A view is a 192-bin HSV histogram with a 4×4 color layout of the 32×32 region, 240 numbers in all, with a weight of 0.7 and 0.3. Views stay in process memory and are lost when the run ends. A new track is compared with the objects of its class that were last seen at most reid_seconds ago, at any detector score. The score is the mean similarity to the three most similar views. What it must reach depends on how many objects of the class were seen in that time, because look-alikes get likelier with their number:

  | | Up to 3 objects | More than 3 |
  |---|---|---|
  | Lost at most 2 seconds ago, nearby and of similar size | 0.60 | 0.70 |
  | Nearby means at most | 2.5 object sizes away | 1 object size away |
  | Similar size means at most | 4 times the area | 3 times the area |
  | Any other match | 0.80, and 0.01 more for each further object | the same, up to 0.90, and at most 4 times the area |

  A nearby object comes before the others, and among equals the highest score wins. If another candidate is less than 0.02 behind and both were once seen at the same time, they are different objects, so the track gets a fresh ID and an uncertain event. A match that is not nearby must also be at least as similar as things that are known to differ: the track and any object of the class in view, and the candidate and any object once seen at the same time as it. Otherwise the track is a new object. Positions are in image coordinates, without correcting for camera motion.
- **Handover.** An object whose track has missed at least two detections counts as lost, although the track still exists. If a new track matches it, the object moves to the new track. The run counts it as handovers.
- **Retrieval by stored descriptor** applies to objects from an earlier session and to objects without views. With hybrid or adaptive appearance, the gallery or a calibration file it replaces matching by views. It considers inactive, same-class candidates within reid_seconds. The clock uses source time within one session and elapsed wall time across sessions. Require confidence ≥ 0.55 on both sides, histogram similarity ≥ 0.90 and a margin of at least 0.08 over the runner-up. Competing claims and unresolved ties get fresh IDs and uncertain events. Reappeared is a proposed match. Similarity is a descriptor score, not a probability.
- **Same place** (`fixed_camera`, off by default) applies before matching by appearance. A new track takes the ID of an unlinked object of its class, last seen in this session within reid_seconds, whose last box overlaps its own by at least 0.5 IoU. The best overlap wins. If both have a descriptor, their similarity must reach 0.60. It accepts low detector scores. The event is reappeared, and the run counts it as same_place. It assumes that the camera does not move, and a similar object put in the same place takes over the ID. If no box overlaps enough, the nearest object lost for at most 2 seconds is taken instead. Its center must have moved by no more than the mean size of the two boxes (the square root of the area), the areas may differ by a factor of 3, and a second candidate must be at least twice as far away.
- **Doubled tracks** get no object ID. A new track that overlaps a track of the same class by at least 0.5 IoU, or shares at least 80% of the smaller box with it, is taken for the same object if the other track has an object ID or a higher score. The run counts it as duplicate_skips. When the first track ends, the double continues its object ID with a reappeared event, counted as double_inherits. A small object in front of a larger one of the same class is therefore not remembered separately while both are tracked.
- **Episodic storage** retains category, first and last UTC times (Unix seconds), latest original xyxy measurement, latest confidence, descriptor, hit count and session. The event history includes source seconds, UTC processing time, session, track and object IDs, event type and available evidence. Moved means successive measured boxes overlap by less than 0.5 IoU. A major descriptor change below 0.45 splits an active link. These heuristics may fragment a changing object.
- **Privacy** excludes person, people, human, face and pedestrian labels from object memory. A weaker conflicting category at ≥ 0.90 IoU is suppressed in memory. An excluded label takes precedence at this overlap. Raw detections remain available in the pipeline. An explicit JSONL trace can include anonymous person track geometry. Classification errors remain possible. No frames, crops, facial features, source paths or credentials are stored in SQLite. The views in process memory hold color statistics, not crops. The database is local and unencrypted. Protect the file and any traces.

### Configuration and retention

Pass a partial YAML file with --config. Defaults are shown below.

```yaml
policy: memory
memory_capacity: 512
history_capacity: 10000
reid_seconds: 30
retention_hours: 168
refresh_ms: 500
motion_threshold: 0.02
```

The recent object table and global event history have independent row caps. Active objects take priority. At capacity new links can be skipped. Old events can roll off while their object remains. Object expiry is relative to the last stored observation, so an active object renews retention. Recall hides expired rows immediately. Writers purge expired objects and their events on first update and approximately once per minute thereafter. An idle database is not physically purged until a writer resumes. Reopening with smaller caps can evict older rows. Deleting an ID cascades to its events. Database files may retain allocated space. Separate traces and backups have independent lifetimes.

## Scheduling

Memory adds two paths to the global motion and maximum-refresh rules. The first checks the latest measured regions against working descriptors. Similarity below 0.80, a missing region, uncertain identity or an unconfirmed or missed track can prompt a refresh after the smaller of 100 ms and half the refresh interval. The second detects local changes in the 96×54 grayscale thumbnail. A 6×6 tile with at least 14 changed pixels triggers detection even if the global change is small. Neither path guarantees detection of a stationary or unobserved object. Refresh still runs at the first available frame after the deadline.

## Checks on 13 December 2026

### Natural crossing

Use [OpenCV 4.11.0 vtest.avi](https://github.com/opencv/opencv/blob/4.11.0/samples/data/vtest.avi) locally. The script checks the file hash. Keep the third-party clip outside Git. Run from the checkout with the [evaluation environment](temporal_evaluation.md).

```powershell
.venv\Scripts\python scripts/crossing.py .cache/vtest.avi runs/crossing
.venv-eval\Scripts\python scripts/evaluate.py runs/crossing
```

The full 795-frame CUDA pass indicated a detector gap near a foreground crossing. A follow-up test used approximate hand-drawn boxes for two pedestrians in frames 124–134 inclusive, including their overlap. SSDLite320 FP32 ran at 0.4 confidence. Independent trackers started at frame 124. Full-frame results were filtered by center inside the evaluation region. Cropped inference used x=488…735 and y=196…335. Only transient track IDs were evaluated.

| Input | Target-region outputs | HOTA | IDF1 | Switches |
|---|---:|---:|---:|---:|
| Full frame | 0 of 22 | 0 | 0 | 0 |
| Selected crop | 22 of 22 | 0.8440 | 1.0000 | 0 |

The region was chosen after inspection. This diagnostic demonstrates sensitivity to object scale in a selected failure case. It does not evaluate automatic region selection or persistent matching.

### Re-entry

Run `python scripts/reentry.py`. Each of six deterministic 10 FPS clips starts with one or two colored targets, empties for two seconds and introduces a target in a different location. A contour detector removes model variability. Separate temporary databases are closed and reopened for scoring. Delay includes the second detection required to confirm a new track.

| Case | Outcome |
|---|---|
| Same color, changed brightness, distinct distractor | Three correct returns |
| Two identical candidates | New uncertain ID, one missed return |
| Novel color | Correct new ID |
| Unseen but visually identical substitute | One false merge |

There were three correct links out of four accepted and four true returns, giving precision and recall of 0.75 each. First stored evidence after entry took 100 ms in all six cases. The substitute and genuine-return cases have identical pixels and different ground truth by design. No visual matcher can distinguish that pair from this evidence alone. Prefer abstention where a false merge is costly.

### Scheduler and restart

On the [controlled challenge](temporal_evaluation.md), memory and fixed-5 each invoked the detector 24 times in 120 frames. Memory found the entrant four frames earlier but had lower HOTA (0.9167 versus 0.9262). Local change triggered the entry detection. A separate unit test isolates descriptor mismatch with two colors having equal grayscale intensity. These checks do not isolate an accuracy benefit from memory.

Two separate CUDA processes replayed the same 45-frame static dog clip described in the temporal evaluation with three warmups and one shared database. Each made seven calls and skipped 38 frames. The second recovered the first dog's object ID within the 30-second retrieval window. Six conflicting cat observations per run were excluded from memory. This was a restart check, not independent evidence of real-world re-identification accuracy.
