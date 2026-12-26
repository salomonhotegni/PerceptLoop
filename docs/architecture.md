# Architecture and decisions

## Offline object encoders

The [descriptor study](embeddings.md) runs SSDLite, MobileNetV3 Small and ShuffleNetV2 0.5× sequentially. The detector stage selects frames and original pixel boxes. The two independent encoders reread those frames locally. Each model is released before loading the next. Torch imports remain optional. Encoders reject person labels and tiny crops, normalize features and return CPU vectors. No database or live appearance setting changes. The report stores aggregate metrics and pair similarities, without images or vectors.

## Optional appearance gallery

The [gallery](gallery.md) stores per-object appearance prototypes in an optional SQLite table with a cascading foreign key. The existing latest descriptor stays in the objects table. The default writer creates no new table. Before use the writer checks the existing schema, descriptor width and gallery table definition. Gallery updates and object events share one CPU transaction. The matching path reads samples for unreserved objects of arriving classes, ranks candidates once per object and retains the existing runner-up and competing-claim safeguards. The scene viewer and recall exports omit the vectors.

## Time-scoped scene graphs

The [scene command](scene_memory.md) reads the existing SQLite v1 events in a single read-only query. Object IDs are persistent graph nodes. Spatial edges are derived on demand from boxes with an identical session, source timestamp and update wall time. This avoids redundant pair writes, excludes predicted locations and lets existing deletion and expiry rules remove relationships. A query may see partial groups after history eviction. A separate HTML export contains metadata and no descriptors. Manage exported copies separately.

The memory writer tracks full-frame negative evidence in two bounded sets of active track IDs. Confirmed objects can acquire a missing event after two misses and a recovered event on a subsequent same-position observation. No missing event updates the last measured box. Long-gap matching is optional, uses existing CPU descriptors and adds stricter support, similarity and ambiguity checks.

## Free-form questions

The `ask` command opens one memory database read-only and builds a bounded text extract. It applies the expiry and person-label exclusions of the scene command and never selects descriptors. The extract lists sessions, up to 1,000 most recently measured objects with status, hit count and last measured box, the latest update with at least two measured objects and the image-plane relations of up to 16 of them, up to 24 evenly spaced measured updates and the newest notable events. Object rows summarize routine seen events. Notable events beyond `--max-events` (default 1,000, maximum 20,000) are counted and omitted. Nothing is written.

One request carries a fixed system prompt that defines event semantics and caveats, then the extract and the question. `--dry-run` prints the identical request offline. Provider SDKs stay optional imports. `bedrock` calls Converse through boto3 with the caller's AWS credential chain, including Bedrock API keys, and defaults to the Ergo global cross-Region inference profile with a 16,000-token limit. `anthropic` uses the SDK credential chain and requests medium effort and the server-side refusal fallback for current Claude models. `openai` posts to any Chat Completions endpoint with the standard library. Flags take precedence over PERCEPTLOOP_* variables, then defaults. Model variables are per provider, so switching provider never sends another provider's model ID. Keys are never accepted as flags. OPENAI_API_KEY goes only to api.openai.com, and no key is sent over plain HTTP to a non-loopback host.

Answers are model output, not measurements, and inherit detector, tracker and matching errors. Frame size is not stored, so positions remain pixel boxes. Clock times record processing, so offline replays compress them. Source seconds stay authoritative. Recency truncation can omit early events from a long history. Default tests use fake provider modules and run offline. Optional tests check requests against the real SDKs when they are installed.

## Optional motion compensation

With `flow: true`, the tracker prepares a motion estimate before checking memory and scheduling detection. The tracker keeps one grayscale image with a maximum side of 384 pixels. A pending asynchronous snapshot shares that immutable reference and its incoming displacement. On delivery, the corrected branch computes a new displacement from the detector image to the current frame. No frame history grows with detector delay.

Forward and backward pyramidal Lucas–Kanade passes check up to 240 corners. Reject failed matches, forward errors of 24 or more, round-trip errors of 1.2 pixels or more and points outside the image. Median translation requires 60% consensus within two thumbnail pixels. Background estimates need 12 points outside all prior boxes. Local estimates need three points inside a box inset by 12% per side. All displacements return to original pixel coordinates. Skip flow across resolution changes and time gaps over 250 ms.

The Kalman prediction first applies camera translation. For supported objects it blends 80% local velocity relative to the camera with 20% prior velocity. The filter retains its existing process covariance. Flow supplies a prediction input only. It never increments detector hits, resets misses, writes an observation or replaces detector confidence. The existing detector correction remains authoritative.

An unmatched confirmed track overlapping an observed same-class box at IoU ≥ 0.3 can survive four misses instead of two, subject to the time limit. Missed tracks receive a 0.9 per-miss multiplier in association ranking. The class gate and minimum IoU remain unchanged. Missing local support for a confirmed track requests a full-frame refresh under learned or resource scheduling. Spacing, pressure, the busy gate and refresh priority still apply. Traces expose `flow`, `load.flow_uncertain` and the `flow_uncertain` demand. See the [benchmark](motion.md) for limitations.

## Camera motion

`perceptloop.camera.Camera` estimates how the camera moved, for the tracker and for the [places of lost objects](object_memory.md#contract). It runs on every frame when memory matches objects by views, except with `fixed_camera`, `flow` or asynchronous inference. It uses no detections.

Up to 240 corners of a grayscale image with a maximum side of 384 pixels are followed forward and backward by pyramidal Lucas–Kanade. Points with a round-trip error of 1 pixel or more are dropped. RANSAC fits a shift, rotation and zoom, which at least 12 points and 40% of them must support within 1.5 pixels. If that fails, the camera counts as still for that step.

Each frame is compared with a reference frame, not with the previous one. The reference is replaced, and the motion reported, only when a corner of the image has moved by more than one thumbnail pixel. A still camera therefore gathers no drift, and a slow pan is not missed. Motion is applied step by step to the remembered places and never summed up over the run, because the zoom of a long drive would grow without bound.

The tracker applies the motion before each prediction: to the center, the velocity, their covariance and the size since the last measurement. `Tracker.update` takes it as the optional `move`. Without it the tracker works as before. The C++ tracker has no such input.

The model does not cover depth. When the camera itself changes its place, near objects move differently from the background. A large object that fills most of the view can be taken for the scene.

## Optional asynchronous detector

The synchronous path remains the default. Live and paced streams accept `--async-inference`. Unpaced evaluation retains deterministic source order and requires synchronous execution. The caller owns tracking, scheduling, persistence and OpenCV rendering. One executor thread runs the existing detector with at most one outstanding input. The original image stays available for memory updates. Display drawing uses a copy on submission frames.

A submission saves the tracker posterior immediately before the source frame. While inference runs, the tracker advances with prediction-only updates. At the next poll after completion, a fresh result corrects the saved tracker at the original timestamp, including the original crop bounds. Memory receives the measured image, detections and original source time on the caller thread. The corrected tracker predicts directly to the new frame. This replaces speculative state, without changing any published outputs. A single longer Kalman transition can produce a different process covariance from multiple short steps. Memory lifecycle updates run on accepted measurements, so loss events can lag predictions.

The scheduler defers while busy without consuming a refresh. It can defer a queued frame if its age plus the moving inference cost exceeds the deadline. The initial call and forced refresh can bypass this latency estimate. The worker checks both wall age since decode and source-time age at delivery. Results older than `deadline_ms` are discarded without adding negative evidence and trigger a fresh request. The deadline is a freshness limit. It does not interrupt an executing backend call.

Async trace rows distinguish submitting a request (`detect`) from receiving an older measurement (`completion`). The latter records original index and time, inference and delivery milliseconds, detection count and stale status. The final outstanding result is drained before returning and reported separately under `drained`. It never revises the last frame. Detector time includes backend synchronization. Frame latency includes rendering when enabled and excludes trace serialization. The [replay protocol](realtime.md) explains how to interpret both latency measures.

## Learned scheduling

Schema 1 still accepts the original eight coefficients. Schema 2 adds six fixed piecewise-linear terms to the same input vector. Each term is the positive part of one feature minus a fixed knot. The feature list records order and knots. The predictor uses the same bounded JSON loader, CPU scoring path and pressure rules. The [signal comparison](robustness.md) retrains each reduced model with excluded inputs and their interactions zeroed. All variants retain the same tracking and memory pipeline, so this measures decision quality and does not isolate feature extraction cost.

The opt-in `learned` policy requires a local `value_model` path. Scheduler construction reads a bounded JSON document and checks the feature order, schema, coefficient count and finite ranges before starting capture. No serialization of executable Python objects is involved. The model runs on the CPU alongside tracking and shares the resource policy's motion thumbnail, projected memory checks and load measurements. The default remains full inference.

The scheduler scores optional decisions using [estimated four-frame detection gain](learned_scheduling.md). A low score allows waiting up to 1.5 times the effective spacing. A deferred call can save up to half a nominal interval for a later call. Compute spacing stays in force. Queue, GPU and VRAM pressure cancel saved time. The first call and refresh override spacing and clear credit. The rate is a soft target. ROI and heuristic ablations remain specific to the resource policy.

Traces include nullable `predicted_gain` and the effective spacing. A high score can still yield a deferred call. The reasons `value` and `value_timeout` distinguish predicted benefit from the maximum voluntary wait. A skip continues to pass None into tracking.

## Annotated offline runs

`OfflineFrames` pulls one image per request with a fixed source clock. This bypasses live capture pressure and keeps the production detector, scheduler and tracking path. Only the evaluator sees annotations. TrackEval runs in a separate environment to isolate NumPy requirements. The [natural-video protocol](scientific_evaluation.md) defines scoring and split selection.

The training label generator branches from `Tracker.fork()`. Each branch owns its Kalman posterior and covariance, lifecycle counters, clock and next identifier. The next prediction rebuilds the transition from elapsed time. Only the sampled rollout updates the main tracker and memory. Branches measure short-term box quality and omit future memory effects.

## Live pipeline

The milestone runs one source, one capture thread, one inference consumer and optional HighGUI rendering on the caller thread. CLI resolves settings and constructs the detector before opening the camera. The capture owner timestamps each decoded BGR uint8 frame using a monotonic clock and assigns an increasing index. A frame belongs to the consumer after dequeue. Only the display path mutates pixels. Detection returns CPU values with pixel xyxy corners in original coordinates, category and confidence. No raw frames are persisted. `--record` writes annotated frames only on request.

## Threads and disk writes

While the detector runs on the CPU, `run` limits OpenCV to one thread and restores the setting afterwards. With several, OpenCV's threads and the detector's threads compete for the same cores after every image operation, which made some detections take twice as long. With a detector on CUDA, OpenCV keeps its threads.

A run with `--db` switches the file to SQLite's write-ahead log with `synchronous=NORMAL` (`Episodes.stream`) and returns to the default rollback journal on close, so a finished database is a single plain file. If another program still reads at that moment, the file stays in the log mode until a later run closes it. The default mode waited for the disk several times per detection, about 10 ms on the DS4E NVMe disk, against 0.1 ms with the log. The [object memory contract](object_memory.md#contract) lists the consequences.

Neither change affects results. On four videos on the CPU and two on the A100, all trace fields except timings, all memory events and all narration lines were identical to 0.8.0.

## Recording and narration

`run --record PATH` writes each processed frame after overlay drawing. The path must be new and end in `.avi` (MJPG), `.mp4` (MPEG-4 Part 2) or `.webm` (VP8). Overlays are drawn for the writer even with `--headless`. The OpenCV writer opens on the first frame at the source's nominal rate, or 30 FPS when unknown, and is released on every exit. Encoding runs on the processing thread and adds to frame latency. VP8 is slow enough to cause drops in paced playback. Capture drops never reach the file, so a recording is not a complete copy of the source. The result counts recorded frames separately from displayed frames.

`--narrate` writes one flushed line per notable event to stderr or a new text file. With object memory it follows each update's memory events and persistent object IDs. Without memory it enables tracking and reports confirmed tracks appearing and leaving. An arrival, departure or move is written once it has lasted `narrate_after` seconds (two by default), stamped with the time it began, and opposite changes within that time cancel out. A missing and a track_lost event give one line. A move means that the box settled in a place that overlaps the last narrated one by less than 0.5 IoU. Changes still waiting are written when the source ends. The database and trace keep every event. Files are stamped with source seconds and live sources with local time. Narration reads existing state and changes no scheduling, tracking or memory decision. The result counts narrated lines.

Video files that carry a rotation mark, as phone videos often do, are turned upright when they are read, in Python and in C++.

## YOLOX backend

YOLOX-S is the default detector. `--backend yolox-tiny`, `yolox-s`, `yolox-m` and `yolox-l` run the official YOLOX ONNX files on ONNX Runtime through the same synchronous detector contract. The optional packages are imported only when the backend starts. The released file is downloaded once to the cache, and its SHA-256 is checked on every start. The graph is changed in memory to accept any input size that is a multiple of 32. Weights do not change.

Without `--input`, each image is scaled so that its longer side is 640 pixels and padded to the next multiple of 32, so recovery and ROI crops get their own input shape. `--input` fixes one size for frames and crops. The result records the option as `input`. `size` in the configuration applies only to SSDLite. The backend runs in FP32 and warns when FP16 is requested. When the process may use only some CPUs, as with `taskset`, it starts one thread per allowed CPU. Release 0.3.0 used every physical core instead, which is ONNX Runtime's default. When CUDA is unavailable or out of memory, it warns and continues on the CPU, like SSDLite. It reports no allocator memory and has no appearance features, so hybrid and adaptive appearance are rejected.

YOLOX-S replaced SSDLite as the default in 0.3.0 because it was more accurate on [KITTI](kitti.md), on 1,000 labelled BDD100K frames and on [100 indoor videos](indoor.md). Without `--backend`, SSDLite is still selected, with a log line, when the settings need it: hybrid or adaptive appearance (so also the `endurance` profile), a `size` other than 320, `--size` or `--cuda-byte-upload`. A missing ONNX Runtime is an error and never changes the detector, so results do not depend on which packages are installed. The JSON result records the detector as `backend`. The calibration, crop and value models in the earlier studies were made with SSDLite detections, so their commands pass `--backend ssdlite` or use adaptive appearance. `keep_confidence` stays off by default because it turns tracking on and lowers the share of tracks that match a label.

## RF-DETR backend

`--backend rfdetr-m` runs RF-DETR Medium (`perceptloop.rfdetr`). It shares the download check, CUDA fallback, thread limit and error handling with YOLOX through `OnnxDetector` in `perceptloop.yolox`. It is opt-in because it is [more accurate](indoor.md#rf-detr) but too slow for real time on a CPU. When it runs on the CPU, it says so in a warning.

The steps around the network follow Roboflow's `predict()`. The image, or a recovery or ROI crop, is stretched to 576 × 576 without keeping its aspect ratio. The network returns 300 candidates, and there is no suppression of overlapping boxes, so one box can appear with two classes. The network numbers classes as the original COCO files do, with gaps, and the backend maps them to the 80 names that YOLOX uses. Resized pixels are not rounded, because that alone moves scores by up to 0.05.

Roboflow publishes PyTorch weights, not an ONNX file. `scripts/export_rfdetr.py` converts them in a separate environment (`scripts/rfdetr-requirements.txt`), removes the local paths that PyTorch leaves in the file, and checks the outputs against the PyTorch model. Two exports gave identical files. The file is an asset of the 0.5.0 release, next to its Apache-2.0 license text, and later versions keep using that address. Its SHA-256 is checked on every start. The C++ runtime does not support it.

## Native runtime

The [C++ runtime](cpp_runtime.md) in `cpp/` is separate from the Python package and is not in the wheel. `perceptloop.tracking.Tracker` stays the reference: a change to its association, lifecycle or filter must be made in `cpp/src/tracker.cpp` too, and `tests/test_cpp_tracker.py` compares the two. The C++ tracker takes an optical-flow estimate as input and does not compute one. The exported SSDLite graph excludes the image transform and non-maximum suppression, so each runtime must reproduce those steps. The model file's metadata tells the C++ detector whether it is SSDLite or YOLOX (`cpp/src/ssd.cpp`, `cpp/src/yolox.cpp`). `perceptloop.yolox` is the YOLOX reference and also the Python backend: change its steps and `cpp/src/yolox.cpp` together. With TensorRT, the input size is fixed when the model loads, and cached engines are stored by model content, input size and precision. The C++ detector can add overlapping tiles to each batch (`cpp/src/tiles.cpp`). `scripts/ssd_reference.py` holds the reference for the tile layout and merge rules, and the Python package has no equivalent. The C++ detector fails when the requested device is unavailable, while the Python detector falls back to the CPU.

## Decisions

1. **Bound work at ingestion.** Live and nominal-FPS file playback evict the oldest waiting frame under pressure. Offline decoding blocks on a full queue so identical inputs can be compared. A separate completion event lets EOF drain the queue without evicting data. The driver may buffer internally. A bounded queue alone cannot guarantee a latency deadline.
2. **Use one synchronous detector contract.** TorchVision owns resize, normalization, NMS and inverse mapping. BGR conversion, transfers and synchronization are part of detector service time. GPU tensors never enter the queue. CPU FP32 is the recovery path for unavailable CUDA and CUDA allocation failures. A fallback changes the benchmark regime, so exclude mixed runs from comparisons. Additional backends should pass identical coordinate and empty-result tests.
3. **Keep the reference inexpensive.** SSDLite uses an existing PyTorch runtime and has a small COCO checkpoint. Default to the trained 320 square. Other sizes override TorchVision's internal fixed transform, which may change anchor behavior. Pin and retest that integration on upgrades. Defer heavier models and extra runtimes until comparison data justifies them.
4. **Separate package defaults from local state.** Package YAML alongside the code so installed commands work outside a checkout. Apply optional configuration then CLI overrides. Place weights under PERCEPTLOOP_CACHE or working-directory .cache. No network calls for mock inference.

## Scheduling and tracking

The association study can pass experimental options directly to `Tracker` from a research script. The default uses three confirmed misses, the 0.25 overlap gate and ordinary prediction output. The study also tests keeping a confirmed track eligible for longer, optionally suppressing its output after three misses, and a second pass for unique same-class matches after a miss. A last-observation variant considers unused detections with IoU at least 0.25 against a confirmed track's most recent measured box within 125 ms and at most two prior misses. Only mutually unique pairs qualify after the normal assignment pass. A separate experimental option resets the motion filter on such a recovery. It places the center at the recovered measurement, zeros velocity and uses fresh covariance while preserving ID and hit history. The age and state caps apply to tracks held for reconnection. These options require explicit construction by the research script. The app uses the default tracker.

The scheduler runs before the detector. Full invokes on every dequeued frame. Fixed invokes when the frame index advances by the configured interval, including any dropped frames. Motion downsamples to 96×54 grayscale and compares against the last detector frame. Pixels changing by more than 20 intensity levels count toward the changed fraction. The default trigger is 0.02. Both sparse policies force detection at startup and on the first available frame at or after 500 ms. This is a refresh rule, not a hard deadline. Inspect gap_ms for overshoot.

`keep_confidence` lowers the score that the detector reports and passes `confidence` to the tracker as `start_confidence`. Detections below it are matched last, only to confirmed tracks with no stronger match, and need an IoU of 0.5 (`weak_iou`). They count as observations and never create a track. Detection counts in the results include them. The option turns tracking on and is off by default.

Use the monotonic read completion clock for live input and frame index divided by nominal FPS for both file modes. This keeps replay independent of processing speed on constant-rate files. Variable-rate timestamps remain unsupported.

An OpenCV Kalman filter estimates each center and velocity in pixels and seconds. The most recent width and height are held constant, apart from the zoom of a [moving camera](#camera-motion). Per-axis measurement standard deviation is 3 px and the acceleration noise parameter is 100 px/s². sigma_px is the model's positional standard deviation, uncalibrated. Greedy one-to-one matching sorts same-class pairs by descending IoU with a 0.25 gate. Ties follow input order. Overlap alone can switch identities during crossings, so the tracker also compares [looks](#looks-in-the-tracker) when object memory is on. Track IDs are sequential within one stream.

Two hits confirm a track. A tentative track expires on its first missed detector update. Confirmed tracks tolerate two misses. None advances predictions without incrementing misses, while an empty result counts against every track. A detector exception stops processing. Age expiry applies even during skips after the greater of one second or twice the refresh interval. At most 256 tracks are kept. Unmatched new observations beyond the cap receive no ID. The tracker keeps no persistent identity.

### Looks in the tracker

When one object covers another of its class, the box of the front one can overlap the old track enough to take it over. Memory cannot repair that, because to it the track never ended. So before a match, the tracker compares what the detection shows with what the track showed so far. If they differ too much, the pair is dropped: the track counts a miss, and the detection may match another track or start a new one, which memory then compares with the objects it knows.

- The look is the 240-number view that memory uses to [recognize returning objects](object_memory.md#contract). `perceptloop.views.Looks` computes it once per box and frame for both.
- A track keeps one blended look: 0.8 times the old one plus 0.2 times the new one at each detection of at least `confidence`. Weaker detections are compared but not blended in.
- The similarity must reach 0.6, or 0.8 if the detection also overlaps another confirmed track of the class by at least 0.1 IoU. Boxes under six pixels on a side are matched by overlap alone.
- A detection that overlaps the predicted box by at least 0.9 IoU always fits. The object has not moved, so it looks different because the light or its picture changed.
- People are never compared. The labels excluded from memory are excluded here too.

`Tracker.update` takes the function that gives the look of a box as the optional `look`. The pipeline passes it whenever memory matches objects by views, except with `fixed_camera`, `flow` or asynchronous inference. With `fixed_camera`, a new track takes the ID of the object last seen in its place, so the check brought [nothing](indoor.md#overlapping-objects). Without it, the tracker works by overlap as before. In the C++ tracker, the caller sets `Detection::look`, and `perceptloop-run` leaves it empty because it has no memory. The [indoor evaluation](indoor.md#overlapping-objects) has the measurements.

## Object memory

The tracker exposes the matched detector measurement separately from the filtered box. Only confirmed detector measurements can enter memory. ObjectMemory handles working descriptors and class-gated association. `perceptloop.views` holds up to 16 appearance views per object of the running session, in process memory, bounded by `memory_capacity`. ObjectMemory uses them to match returns within `reid_seconds`, together with the last box and the number of objects of the class seen in that time. The SQLite schema and the stored 64-float descriptor are unchanged and still serve matches across sessions. For matches by views, the event similarity is the mean similarity to the three best views, not the color score. Episodes manages SQLite transactions, session IDs, retention and retrieval. The memory policy checks the last measured regions before scheduling. See [object memory](object_memory.md) for thresholds, behavior and failure cases.

## Resource controller

The resource policy reads the projected tracker state, memory consistency at projected locations, normalized queue occupancy, sampled GPU telemetry and a rolling detector service-time estimate. A decision selects prediction, one native-frame detector input or one crop. Full-frame refresh uses a separate clock. A crop updates only its thumbnail region. Uncovered tracks receive predictions without negative evidence. See [policy details and evaluation](resource_inference.md).

The optional hybrid descriptor reuses the detector backbone. A temporary forward hook is removed even on failure. Only CPU feature bytes are attached to detections. No feature vectors enter the JSONL trace. The color baseline remains the default.

## Adaptive memory

With `--appearance adaptive`, SSDLite returns deferred pooling functions sharing a single CPU grid per detector result. The functions capture the original detector-local box and shape so ROI translation preserves the pooling coordinates. Tracker states keep only box, class and confidence from the detection. The one-flight worker drops stale results before memory association. Trace output contains no grids, crops or vectors.

The memory transaction gives ambiguous arrivals first access to the pooling budget, then seeds missing references from confident measurements. Pressure can suppress both. Track assignment resolves competing claims before storing any association. Event similarity remains the color score. Aggregate deep verification counts precede conflict resolution.

The optional `deep_anchors` table shares the object foreign key and deletion lifecycle. Each vector expires independently of later color observations. Color and adaptive use 64-float descriptors. Hybrid requires a separate database. Use separate files for experiments to isolate enrollment history. See [protocol and limitations](adaptive.md).

## Planned boundaries

Extend the decision with model and input size. Evaluate selective mask refinement and calibrated crop selection under a measured budget.

Future work includes calibrated identity alternatives, a stronger non-person embedding, structured state and relationship events and natural-language retrieval. Keep predicted states distinct from observations. No biometric matching.

## Confidence and abstention

When a calibration file is supplied, even the full policy instantiates memory. After competing claims are resolved, the optional gate evaluates a proposed return using its selected object's raw color score. A rejected proposal creates an uncertain identity with no initial descriptor. It cannot update the candidate's appearance or contribute a new gallery sample. A subsequent confirmed observation may enroll the separate object. The gate never promotes a rejected proposal or changes an ongoing track.

The bounded JSON input stores four pairs of positive and negative counts under version `color64-pair-v1`. The loader validates the counts, applies smoothing and enforces monotone estimates. Unsupported bands fail closed. Only raw color and adaptive modes without galleries are supported. See [confidence calibration](confidence.md).

The optional SQLite table `match_decisions` extends event history by event sequence number. The writer validates its schema before creating optional tables. Foreign key deletion removes decision rows on event eviction or object deletion. History and JSONL memory events preserve detector confidence where available, color similarity and separate match evidence. Decision values are `accepted`, `unsupported` and `low_confidence`. Summary counters use the `match_` prefix. Existing databases without the extension retain their history format.

## Coverage recovery

The boolean `recovery` setting and `--recovery` CLI flag enable an extra detector pass for full-frame requests. The short image side must be at least 32 pixels and the aspect ratio at least 1.25 in either orientation. A square centered on the long axis uses the entire short side. A scheduled ROI never triggers a nested crop. The pipeline skips the supplement at queue occupancy of at least half, reported GPU utilization at least 95%, or reported free memory below the configured floor. Missing telemetry permits the pass. The decision uses conditions at submission.

Both passes use the same detector, weights, transform and score cutoff sequentially. Original boxes take precedence. The existing ROI transform maps detections to full-frame pixels and rejects artificial-edge truncation. Supplementary boxes are considered in descending confidence order. Person labels are excluded from supplements. Suppress boxes overlapping retained boxes by at least 0.30 IoU within a class or 0.70 across classes. Stop adding at 300 total boxes. Deferred features can retain one CPU grid per pass until the combined result is consumed.

The combined result produces one full-frame tracker update. Both passes share the async deadline and a late result is discarded as a unit. Detector service time includes both passes. Frame budgets and inferred counts refer to detector requests per frame. `detector_passes` adds `recovery_calls` to `inferred`, excluding warmup. `recovery_box` in the trace records the crop at submission. The [coverage study](coverage.md) separates visibility, detection, localization, confirmation, memory coverage and identity outcomes.

## Selective recovery

The boolean `selective_recovery` option and `--selective-recovery` flag enable a per-run planner. It is mutually exclusive with center recovery. Both remain disabled by default. Selective mode enables tracking and memory, with persistence still requiring an explicit database. The planner runs after scheduling and before submission. It cannot turn a prediction or scheduled ROI into an extra detector call.

The planner shares the center mode's geometry and pressure checks. For asynchronous requests it also skips a supplement if current frame age plus twice the scheduler's rolling service time reaches the delivery deadline. Service time includes any previous supplement, so the estimate can be conservative. It starts at zero and cannot guarantee on-time completion. The primary detection still runs. Aborted or stale results cannot update the tracker or memory.

Each planner starts with two crop credits. Each eligible full request adds a quarter credit before selection, capped at two. A submitted crop costs one credit. Geometry, pressure and deadline skips earn no credit. A new scene or resolution change cannot reset the budget. The maximum for N eligible requests is two plus floor((N − 1) / 4) for N greater than zero.

The planner selects the first usable target in priority order. A measured color mismatch in projected working memory comes first. Next come missed, tentative and uncertain non-person tracks within their age limit. Position uncertainty is predicted center sigma divided by the shorter box side. Higher uncertainty breaks ties within priority, followed by lower track ID. The square is centered on the target and clamped to image bounds. A target too large or wholly outside the image is discarded. The first eligible frame of a given resolution falls back to a center probe.

The motion fallback stores one 96 × 54 grayscale thumbnail of the last eligible full request. Changes above 20 intensity levels must affect at least 14 pixels in a 6 × 6 tile and at most 35% of the thumbnail. The changed-pixel centroid of the strongest 3 × 3 tile neighborhood determines the crop center. Budget skips still refresh the thumbnail. Motion is a scheduling signal only. No detector measurement is inferred from it.

Selective mode filters supplementary boxes within one pixel of any physical frame edge, in addition to the artificial crop boundaries. This reduces partial views entering object memory. It can also discard valid edge objects. The filter applies before merging, in both synchronous and asynchronous paths. The original full-frame and center-mode acceptance rules remain unchanged.

The trace adds `recovery_reason` alongside `recovery_box` at submission. The result includes a `recovery_reasons` histogram for full requests when a recovery mode is enabled. The existing detector pass accounting and one-update association rules still apply. See [measurements](selective.md).

## Learned crop placement

The optional `crop_model` setting and `--crop-model` flag require selective recovery. This is separate from the learned scheduling policy's `value_model`. A bounded local JSON file holds seven linear weights, the ordered feature names and schema `crop-ridge-v1`. The loader rejects unknown fields, invalid parameter types, nonfinite or out-of-range values and files larger than 4 KiB. No model code is deserialized.

The existing planner decides whether to spend a crop credit. Only after approving a crop does it score the proposed square and the distinct center and two end positions along the long axis. All candidates share the same side length. Ties favor the original proposal. Scoring uses changes since the previous eligible thumbnail, local edge density, contrast, brightness and distance from center. Ranking runs on the CPU using the existing thumbnail and introduces no extra detector pass for that request. Only the chosen crop reaches SSDLite. Standard boundary, person exclusion, overlap and stale-result checks still apply.

The trace records `recovery_proposal` for the heuristic position, `recovery_box` for the selected position and `recovery_reason` for the scheduling signal. The summary records `rerouted_crops`. Moving a crop can alter future tracks and timing. The [placement study](crop_selection.md) separates this feedback from fixed-schedule comparisons.

## Robust visual memory

`--robust-memory` requires a positive long-gap horizon and the color or adaptive matcher without gallery samples. It enables memory even for a full policy. The default stays off. Each accepted, confirmed, measured, non-person observation with detector confidence at least 0.75 can enroll a 64-float color histogram. Uncertain observations and newly proposed returns do not train their own match. The existing latest descriptor, confidence and event history retain their original semantics.

The additive SQLite table `identity_views` holds up to 16 slots per object. A unique session and source-time pair prevents duplicate enrollment for the same object. When full, compare all 17 views and discard the lower-confidence member of the closest pair, breaking confidence ties by age. Each view has a separate wall-clock expiry. Matching uses source time within the same session and UTC age across restarts. Only views beyond the short horizon and inside the long horizon count.

The fallback runs when ordinary matching produces no proposal. It requires a query confidence of at least 0.75, an unreserved same-label object with at least three stored hits and three eligible high-confidence views. The best similarity must reach 0.96, the second at least 0.94. The winner needs a 0.12 lead over the other objects' eligible historical and current scores. Collision checks and any configured calibration veto still apply. The selected similarity is a maximum over multiple observations, so the original calibration's reliability estimates may change.

For accepted history matches, `long_return` retains detector confidence and best similarity. The trace and recall history add `corroborating_similarity` and `view_count`. The `history_recovered` counter is a subset of long returns. The `identity_recoveries` table references event sequence numbers. Both optional schemas are checked before creation. Forgetting or evicting an object cascades to its views and event evidence. Expiring an individual event deletes its recovery evidence. Disabling the mode stops new enrollment and matching with stored views. Existing rows remain subject to expiry and deletion. See [measurements](identity.md).

## Fast visual memory retrieval

`--fast-retrieval` requires robust memory. The scalar implementation stays available by default. Both modes use the same parent query, eligibility filters, confidence vetoes, one-to-one assignment, events and SQLite schema. People remain excluded. No extra model or index file is required.

The CPU cache uses up to `memory_capacity` slots, growing on demand. Each reserves 16 little-endian 64-float descriptors, 16 timestamps, 16 session flags and an earliest expiry (4,248 bytes total). Empty histories can be cached. The pipeline reports cumulative object hits, misses and batch reads alongside resident object count and allocated array bytes in `retrieval_cache`. These exclude Python bookkeeping, SQLite and transient allocations.

Missing views are loaded in batches of up to 512 objects. Source time controls same-session ages and wall time controls older sessions. Each query recomputes eligibility. NumPy screens normalized color histograms at 0.839, below the lowest possible blocking rival (0.96 minus 0.12). Every eligible view of a contender is rescored with the scalar dot product to preserve thresholds and support counts. Two distinct scores above 0.881 preclude a 0.12 lead even at a winning score of one. Larger-than-capacity candidate sets use scalar search.

SQLite owns the history. Managed enrollment, forgetting and eviction drop affected slots. Parent expiry clears the cache. Earliest view expiry invalidates the corresponding slot before reuse. Rollback, clock reversal, unexpected connection changes and external commits detected at update boundaries invalidate cached data. Closing clears the buffers. Use a single writer per run. External changes during an update are only checked at the next synchronization.

## Memory lifecycle telemetry

In robust mode the result includes a final `lifecycle` snapshot after draining inference. The same snapshot appears alongside approximately once-per-second resource samples in an explicit JSONL trace. It contains physical counts of objects, events and identity views, allocated SQLite bytes (page count times page size) and reusable page count. Counts include rows pending periodic cleanup. They exclude sidecar files and say nothing about the identity eligibility of a stored row. Cache snapshots use cumulative counters for this run. Sampling adds SQL reads outside the association timer and can affect later frames.

`memory_update_ms` measures synchronous work inside ObjectMemory.update, including maintenance and transaction completion. Null means no update ran for that output. An asynchronous completion applies to its original source frame, while the timing is logged on the current poll frame. Stale completions never update memory. A final drain has no output frame and contributes only to final state and delivery metrics. Frame age runs from decoded frame readiness through processing, before telemetry and trace output. Detector delivery measures the interval from the submitted frame's readiness through collection of its result, before association.

Resource samples include process CPU percentage since the previous sample. One busy logical core corresponds to 100%. Process RSS is sampled. CUDA allocator peaks are per process and include warmup. The paced study isolates each run in a fresh process. Per-frame traces require explicit opt-in and include track metadata. Store them in ignored directories.

## Deadline-aware asynchronous inference

`deadline_aware` is a boolean, disabled by default, requiring the resource policy and asynchronous inference. `--deadline-aware` and `--no-deadline-aware` override YAML. The full-inference baseline, one-job limit and synchronized detector boundary stay unchanged. Both asynchronous modes allow one nanosecond of subtraction error at the freshness boundary. This keeps six frames at 30 Hz within a 200 ms deadline. The deadline is a freshness limit. Individual detector calls cannot be interrupted.

When explicitly requested, warmup runs synchronously on the single inference worker in deadline-aware mode. The same worker handles subsequent timed detector calls. Baseline warmup stays on the calling thread. Warmup finishes before timed capture and contributes no measurements, budgeting samples or memory updates.

For a local video file, `--warmup-preview` uses the decoded first frame for a positive `--warmup` count. The capture holds frame zero before the reader starts and supplies a copy to warmup. Once paced or offline processing starts, that held frame enters the same queue and accounting path as every later frame. The result reports preview decode and warmup times outside measured playback.

`--cuda-byte-upload` transfers the RGB input as uint8 for SSDLite on CUDA, then casts to FP32 before the existing normalization. The CPU path, including fallback, uses the combined conversion. Both options are explicit CLI switches.

The collector tracks the most recent 32 primary, crop and collection durations separately. A nearest-rank 80th percentile for each stage limits the influence of occasional slow calls. These estimates are heuristics. The sum of two percentiles has no fixed probability interpretation. Before a request, `load.primary_budget_ms` reserves the primary and collection estimates. Nonmandatory work can wait when frame age plus the estimate exceeds the deadline, even with an empty capture queue. That estimate is capped at 90% of the deadline for admission so fresh frames can probe recovery after a slowdown. Initial and forced refresh work still runs when the worker is free. Compute spacing continues to use total observed detector cost.

The worker receives an immutable estimate at submission. After the primary returns, the worker compares elapsed wall time from readiness plus estimated crop and collection cost with the deadline. Equality vetoes the crop. A missing crop history uses the current primary duration. Collection initially reserves zero. After 32 completions without a crop, old crop estimates are cleared. This check replaces the selective planner's preflight estimate of twice the blended detector cost in deadline-aware mode. Existing pressure and credit limits still apply. The planner recovers spent credit for a veto when the result is collected. Only executed crops contribute to pass and reroute totals. A veto retains the primary detections, including an empty result. A stale completion is discarded in full based on the greater of source and wall age.

Asynchronous traces now include dispatch (frame readiness through worker start), primary, optional crop including merge, and collection (worker finish to poll), all in ms. Their sum gives delivery before tracker correction or association. `recovery_box` and `recovery_reasons` describe requests. Link them by frame to the completion or final drain. `crop_ms` is null when no crop ran, `crop_reserve_ms` includes pickup for a guarded request and `crop_veto` records a cancellation. The run reports `crop_vetoes`. No images or descriptors are added to telemetry.

## Event-driven delivery

`event_driven` is a boolean, disabled by default, requiring asynchronous inference. It works with live input or paced video. Deadline-aware scheduling is independent. A single event wakes the processing thread when capture publishes a frame, capture terminates or the outstanding detector future finishes. Completion callbacks only set the event. The detector thread never updates the tracker, scheduler or SQLite. There is still one outstanding request and no additional frame or result queue.

The consumer clears the signal before inspecting the queue and future. Work already published remains discoverable. Work arriving during inspection sets the event again. A queued frame takes priority, preserving the existing poll with its source timestamp. With an empty queue, the consumer can collect the completed result before the next frame arrives. The stale test uses elapsed wall time and the most recently processed source timestamp. The original observation time and tracker snapshot are preserved. The next frame advances the corrected tracker through the ordinary prediction path. No frame is invented or redrawn. A skipped detector call remains prediction only. Empty measurements are applied and stale measurements never update the tracker or memory.

The wait uses a single ten-second stall deadline per frame, even across detector notifications. No timer polls the future. If no further frame arrives, the completion is carried to the final drain. Otherwise the next trace row records the completion, the associated memory events and update time once. Between-frame work can influence the next admission decision and the deadline predictor's measured collection cost.

For both asynchronous modes, `delivery_ms` ends at collection. `applied_ms` ends after tracker correction and memory update. `output_ms` ends after processing the next output that can reflect that correction. All three start when the submitted frame was ready after decode. The latter two are null on stale results. A drain has no output latency. The run reports cumulative `between_frames`, successful event waits (`event_wakeups`) and CPU seconds across process threads during processing. These wakeups include capture notifications and exclude waits on the polling mode's frame queue. They are distinct from OS context switches.

## Deferred object identity

`defer_identity` is an opt-in boolean requiring robust memory. The CLI accepts `--defer-identity` and `--no-defer-identity`. This changes when an unresolved observation creates an object. It does not merge stored objects, revise earlier outputs or lower any identity threshold.

Only confirmed, observed, unlinked, non-person tracks with a valid color descriptor and an eligible unreserved long-gap history of the same class can wait. A rejected or unresolved query can start waiting if confidence is below 0.75 or the best available similarity is at least 0.80. These are retry criteria. Acceptance still requires the existing matching, margin, support, calibration and one-to-one assignment rules. A fresh measurement runs the full decision again with currently eligible objects. Existing assignments are never displaced to satisfy a retry.

The CPU map stores the tracker ID, first and last measured source times and count, capped at `memory_capacity` entries. No candidate ID, descriptor, image or extra database row is retained for a pending decision. A track can defer up to three distinct measurements within one second. On the fourth eligible measurement, at or beyond one second, or if history becomes unavailable, normal assignment proceeds. This is measured in source time. An idle camera or prediction-only interval cannot create an object. Disappearance drops the pending entry. Restarts preserve only committed objects. A track may therefore end without a persistent ID.

The trace's `identity_waits` list records attempts separately from committed memory events. Each attempt includes the original measurement time, detector confidence, available similarity and any calibration evidence. On resolution the committed event adds `deferred_measurements` and `identity_delay_ms`. Run counters distinguish individual deferrals, reused IDs, new IDs, abandoned waits and pending identities at shutdown. A final drain may affect counters without an output trace row. The schema, eviction, retention and deletion contracts are unchanged.

## Validated identity default

The [independent comparison](independent.md) keeps `defer_identity` false. The experimental option remains available. No runtime, SQLite or detection contract changed in Milestone 24. Full-frame detector replay scores annotations after association. Isolated box tests intentionally bypass detection and tracking with synthetic confidence. Their results are kept separate. Neither validation path changes online settings.

## Endurance audit

The [endurance harness](endurance.md) launches six isolated paced processes. Each uses a temporary copy of the same memory seed and the same replay. The runner reopens each database read-only, compares row counts with the final snapshot and checks integrity, foreign keys and per-object view limits before cleanup. Only the aggregate audit, configuration, logs and measurement traces remain in the local run directory.

Operational timing buffers remain bounded. The offline report reads complete traces one trial at a time and includes any shutdown completion in request statistics. Source windows group requests by submission frame. Frame age measures output processing after decode and can remain low while the worker is busy. Samples without idle-worker allocator readings stay missing. This study leaves runtime defaults and the storage schema unchanged.

The focused DS4E experiments live in checkout scripts. The Linux memory sampler reads the child benchmark's `smaps_rollup` and status from the parent using a ten-second cadence. It associates each sample with the last complete trace frame and preserves absent samples. The original paced runtime resource sampling, trace schema and wheel contents do not depend on this sampler. See the [experiment protocol](ds4e_a100.md#focused-paced-experiments) for the comparison and telemetry gates.

## Local release contract

The [0.1.1 wheel](local_release.md) keeps the default full-inference path. The opt-in endurance profile packages the Milestone 25 scheduler, memory settings and immediate assignments. Its device defaults to automatic selection. Calibration is a separate explicit CLI input. Without it, the tracker uses uncalibrated matching. Profile loading has no dependency on the checkout. The CLI reports installed metadata with --version.

The [builder](../scripts/local_release.py) stages an explicit runtime allowlist in two clean directories with a fixed build timestamp. Both wheels must match byte for byte. It checks archive integrity, member names, duplicates and runtime contents against the source. When adding a runtime module or resource, update the list and packaging metadata together. The audit checks file membership and bytes. Review changes within allowed source files separately.

## Live object colors

The OpenCV preview uses the raw class name for the box and filled label. Track IDs, memory IDs and observed or predicted state remain text annotations. TV and monitor share green, cup uses blue, keyboard uses yellow and cell phone uses purple. Other labels use a fixed palette or a stable hue derived from the normalized name. Similar hues can occur, so text remains visible. This display-only change leaves inference, stored observations and headless traces unchanged.
