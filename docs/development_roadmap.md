# Development roadmap

The [embedding study](embeddings.md) separated detector misses from threshold failures. ShuffleNetV2 recovered more pairs than color in this pilot but falsely linked different cars. Next evaluate selective reranking of ambiguous object matches, using independent sessions, a fixed false-link budget and measured latency per scene.

The [scene memory pilot](scene_memory.md) adds spatial and temporal queries. The [gallery experiment](gallery.md) found no extra recoveries with four slots versus one on the sampled clips. Next distinguish missed detections, fragmented tracks, weak confidence and rejected matches. Evaluate independent sessions with controlled lighting changes and visually similar distractors before changing defaults.

The [motion study](motion.md) tested translation compensation and overlap handling with shared detections. Next isolate camera and local displacement effects, investigate bmx-trees failures and repeat the delayed comparison on independent clips.

The [first learned scheduler](learned_scheduling.md) completed a three-budget pilot. The [signal comparison](robustness.md) added a timer control, a spline model, feature ablations and paced playback. [Asynchronous inference](realtime.md) improved on-time HOTA in a paced pilot while full-timeline identity scores declined. Next measure delayed association errors and test motion compensation on independent footage with repeated runs at matched call counts.

Work in dependency order. Gates below are targets until verified.

Detection, tracking, bounded memory and resource-aware scheduling are implemented. See the [temporal baseline](temporal_evaluation.md), [memory evaluation](object_memory.md), [three-budget study](resource_inference.md) and [held-out natural-video pilot](scientific_evaluation.md). The pilot found a tie across the threshold grid. Expand non-person distractor pairs and address crop-induced identity fragmentation before expanding models.

| Priority | Prerequisite | Deliverable | Acceptance gate |
|---|---|---|---|
| 1 · detection baseline | Local diagnostics | CLI, capture, SSDLite, metrics, smoke fixture | Offline fixture processes every frame, live queue never exceeds capacity, CPU and available CUDA return valid boxes, shutdown releases camera |
| 2 · measurement | 1 | Timestamped warmup-aware traces and sustained runs | Three repeated 10-minute runs per device, report p95/p99, drops, process RSS and VRAM trend, investigate any sustained growth before setting FPS targets |
| 3 · tracking | 2 | Motion prediction, association, lifecycle and full/fixed policies | Tests distinguish skipped vs empty updates and handle gaps, report HOTA, IDF1 and switches on a pinned sequence |
| 4 · memory | 3 | Bounded CPU history, SQLite episodes and events | Restart retrieval, expiry, ambiguous matches and deletion pass tests. Report re-entry precision, false merges and delay |
| 5 · adaptation | 4 | Motion, uncertainty, memory and pressure policies | Every decision has a reason, forced refresh checked on static-entry clips, compare at three matched budgets with ablations |
| 6 · scale | 5 and server access | Linux A100 reproduction, larger models, learned policies and distillation | Reproduce baseline headlessly, evaluate held-out sequences and rerun the selected policy on the deployment GPU |
| 7 · release | 6 and license review | Optional optimized runtimes, API, dashboard, containers and reports | Parity tests, bounded multi-stream soak, reproducible clean install, privacy and distribution review |

Segmentation and open-vocabulary models require separate checks for code and weight terms, latency, peak memory and accuracy. DS4E access was verified for the headless A100 baseline. SLURM and public release are unconfirmed.

## Milestone 13

[Adaptive verification](adaptive.md) is available experimentally. Keep color as default. Next, measure same-class distractor rejection with a larger independent set of vehicles, separate calibration and test sequences, and explicit abstention costs. Require improved return coverage at a fixed false-link budget before changing defaults.

## Milestone 14

[Calibrated abstention](confidence.md) prevented one known false link and tied color on covered returns. Next, isolate detection, confirmation and association failures on the 25 uncovered restart trials. Compare coverage and false links together before adjusting cutoffs or promoting a matcher.

## Milestone 15

[Coverage recovery](coverage.md) measures the cause of each missed restart window and adds an optional center crop. The four newly covered trials share a single reference. Next, compare selective crop scheduling with full-frame requests at matched detector time on independent small-object sequences. Require additional correct returns without new false links or excess stale results before changing defaults.

## Milestone 16

[Selective recovery](selective.md) retained the center mode's restart outcomes with fewer supplemental passes on the reused panel. Next, compare learned or heuristic placement with a fixed center crop on the same selected requests and a periodic baseline at equal pass counts. Evaluate independent, consented object sequences with annotated returns near image boundaries before promoting a default.

## Milestone 17

[Matched crop placement](crop_selection.md) produced no additional correct returns with learned ranking. Keep heuristic placement for selective mode. For Milestone 18, investigate why covered returns fail. Separate class and support gates, appearance drift, ambiguous alternatives and confidence vetoes. Evaluate any revised enrollment rule against the same false-link controls and separate clips.

## Milestone 18

[Robust visual memory](identity.md) recovered two additional returns across two replay sets. Keep it optional. Next, reduce the cost of large same-class searches using batched comparisons and a bounded CPU cache. Verify exact decision parity, eviction, expiry, deletions and memory usage before enabling any acceleration by default.

## Milestone 19

[Fast retrieval](retrieval.md) preserves scalar outcomes on the locked replay. Keep the CPU cache optional while measuring its value under churn. For Milestone 20, replay longer mixed sequences with file-backed SQLite, varying class counts, enrollment rates and return intervals. Track cold starts, cache hit rates, frame age, dropped frames and peak memory alongside identity decisions.

## Milestone 20

[File-backed paced replay and lifecycle testing](sustained.md) found lower p95 association times with the cache and exact event parity under controlled churn. Detector delivery still reached 175 to 231 ms at p95 across runs. For Milestone 21, separate detector execution, supplemental crops, collection delay and association. Evaluate deadline-aware scheduling against matched budget and coverage controls, including longer uninterrupted trials and labeled returns.

## Milestone 21

[Deadline-aware inference](deadline.md) shortened first delivery on the measured CUDA replay. Later delivery p95 remained near 170 ms. Keep the policy optional. For Milestone 22, test earlier result collection between frames, with explicit CPU and wakeup limits. Preserve single-flight inference and causal tracker updates. Compare against identical source windows and detector budgets, checking stale results, timely target coverage and repeated identities.

## Milestone 22

[Event-driven delivery](delivery.md) reduced collection and corrected-output latency in both paced pairs, with a small increase in process CPU. Repeat identity continuity remains weak for horse and sheep. For Milestone 23, diagnose identity fragmentation across re-entry. Compare support, appearance drift, tracking interruptions and competing candidates on labeled returns and same-class negative controls. Preserve the measured delivery budget and keep appearance matching restricted to non-person objects.

## Milestone 23

[Deferred identity assignment](permanence.md) restored the horse ID on 14 of 14 repeated transitions across two paced trials. Immediate assignment retained 5 of 14. Sheep continuity remained poor, three short restart queries lost coverage and fewer paced frames carried persistent IDs. Retain the immediate default. Prioritize independent validation before further tuning.

## Milestone 24

[Independent validation](independent.md) is complete. Keep immediate assignment for the local version. Deferral gained two detector links on one snowboard but lost short-window coverage and added controlled false links. The 12 evaluation clips are now reserved. Carry the event-driven, deadline-aware configuration with immediate assignment into the endurance study. Two local milestones remain.

## Milestone 25

The [endurance study](endurance.md) completed three ten-minute runs per device. All frames and requests reconciled and every reopened database passed. Keep the CPU deadline limitation explicit in release examples. One proposed local milestone remains.

## Milestone 26

The [local release](local_release.md) is complete. [Verification](release_verification.md) covers independent builds, clean offline installation and real detector checks. No proposed local milestones remain. This closes the local research version. Public distribution and server validation remain separate.

## Local finish line

The original brief names three phases and leaves the number of milestones open. The following three milestones after 23 are a proposed stopping point for a local research version. New experiments can go to the backlog unless they block an acceptance check.

| Milestone | Deliverable | Completion check |
| --- | --- | --- |
| 24 · Independent identity validation (complete) | Freeze the candidate policies and evaluate new non-person sequences with same-class distractors and brief appearances. | Publish a local comparison of correct links, false links, unsupported pairs, assignment delay and linked coverage on the same held-out pairs. Keep the existing default if the candidate costs coverage or adds false links. |
| 25 · Endurance and resource limits (complete) | Run the chosen configuration through the roadmap's sustained CPU and 4 GB CUDA protocol. | Complete three ten-minute runs per device. Reconcile every frame and request, verify storage bounds, inspect RSS and VRAM trends, investigate sustained growth and document p95 and p99 latency. |
| 26 · Reproducible local release (complete) | Package the selected defaults, examples and limitations with a local installation guide. | Verify a clean virtual-environment install, bundled profiles, offline tests, smoke run and one documented replay. Review data, model terms and privacy. Keep personal files, clips and weights outside the package. |

Phase 2 starts with the [DS4E A100 baseline](ds4e_a100.md), then covers larger models, policy training and transfer. On 14 December 2026, the NVIDIA A100 80 GB PCIe ran the headless SSDLite baseline with the local_4gb profile, FP32, full inference and five warmups. It processed and inferred all 120 frames in 1.917 seconds (62.58 FPS offline), with zero dropped, skipped, pending or rendered frames. Detector inference p95 and p99 were 18.50 and 24.01 ms. The CUDA device stayed active throughout.

On 14 December 2026, DS4E reproduced the [Milestone 25 paced study](endurance.md) with three CUDA and three CPU trials. All six captured 18,000 frames and passed frame, request and SQLite checks. CUDA delivery p99 was 63.08–63.36 ms across the three trials, with no stale requests. CPU delivery p99 was 67.78–80.88 ms, with one stale request across three trials. One CUDA trial’s sampled RSS rose 26.18 MiB from minute two to ten while CUDA allocator levels stayed flat. See the [local comparison](../runs/ds4e-endurance/comparison.md) for per-trial results and the laptop reference.

### Phase 2 follow-up

The NVIDIA A100 80 GB PCIe on DS4E is the current development and acceptance target. The completed Windows measurements remain historical references.

1. Audit high-RSS endurance trials and repeat the original FP32 workload with Linux process memory sampling. The trace audit found that CUDA trial 4's largest increases occurred while cache arrays, SQLite pages and sampled CUDA allocation were flat. Both [focused repeats](../runs/ds4e-a100-memory-20261214T140308Z/analysis.md) passed on the byte-identical replay. Each produced 60 memory samples and a 0.47 MiB increase in mapped RSS from minute two to ten. The original increase did not recur. Its cause remains unresolved.
2. The [matched precision comparison](../runs/ds4e-phase2-20261214T142558Z/precision/summary.json) kept the queue at two frames. FP16 covered 88.33% of targets versus 88.25% for FP32, raised median trial delivery p95 from 62.17 to 66.35 ms, and kept the same peak CUDA allocation. Retain FP32. The [FP16 queue comparison](../runs/ds4e-phase2-20261214T142558Z/queue/summary.json) lowered median trial delivery p95 from 67.04 to 65.95 ms with four frames, below the 10% benefit gate. Retain the two-frame queue.
3. The [offline detector screen](../runs/ds4e-phase2-20261214T142558Z/detectors/summary.json) advanced Faster R-CNN MobileNetV3 320 FPN with a +9.87 point paired HOTA gain (95% interval +4.66 to +14.16). SSD300 VGG16 did not clear the interval gate. The [learned scheduler](../runs/ds4e-phase2-20261214T142558Z/learned/6hz/summary.json) failed the 6 Hz HOTA gates against both exact-call uniform and timer controls. Retain existing scheduling defaults. The [paced Faster R-CNN comparison](../runs/ds4e-phase2-20261214T142558Z/paced-detector/summary.json) passed on DS4E. Complete-timeline HOTA gained 4.62 points in both pairs, with zero drops. Peak CUDA allocation rose from 44.99 to 128.94 MiB, and identity switches rose from 29 to 88 per replay. The [association audit](../runs/ds4e-phase2-20261214T142558Z/paced-detector/association-audit.json) found 46 switches per 1,000 CLEAR matches for SSDLite and 89 for Faster R-CNN. Faster R-CNN remains a research candidate for detection-first workloads. Verify the identity trade-off on DS4E before considering a change to the default detector.
4. The [association study](../runs/ds4e-association-20261214T161314Z/analysis.md) tested frozen detector observations on two development panels. Hidden retention reduced Faster R-CNN's normalized switch rate by 7.4% on the 30 FPS stress replay, below the 20% gate. No variant advanced to the frozen paced panel. The [assignment follow-up](../runs/ds4e-assignment-20261214T191221Z/analysis.md) traced 39 switches with continuous eligible boxes. The last-observation fallback reduced normalized switches by 7.1% and lost 154 matches, all on the dog clip. It failed the switch, match retention and unmatched prediction gates. The dog-clip audit found 119 lost matches where the assigned measurement met the scoring overlap gate and the filtered output did not. A motion reset on fallback recovery cleared the development gate with 21.3% fewer normalized switches and all 2,133 matches retained. The [motion-reset follow-up](../runs/ds4e-dog-association-20261214T192632Z-LeI1KQ/analysis.md) restored 154 dog matches on development. On the frozen paced replay it gained 5.64 to 5.66 HOTA points and met both frame-age and drop limits. It failed identity acceptance in both pairs, with 82.07 switches per 1,000 matches versus about 46 for SSDLite. Keep SSDLite as the default.
5. The [separate development check](../runs/ds4e-association-transfer-20261214T200528Z-F50T8w/analysis.md) did not reproduce the held-out detector switch ordering. Default Faster R-CNN scored 16.84 switches per 1,000 matches versus 25.00 for SSDLite. Motion reset reduced that rate to 13.47, removing one of five repeated switch patterns. The 775 unmatched Faster R-CNN outputs all fell below 0.5 IoU with the scored targets. Selected-instance annotations limit the interpretation of those counts.
6. The [blinded box audit](../runs/ds4e-box-audit-20261214T212502Z/analysis.md) reviewed 18 distinct unmatched boxes on 40 fixed development frames. Nine Faster R-CNN dog observations covered birds, eight boxes were poorly localized around scored objects, and one was uncertain. No sampled proposal covered a clear unscored same-class object. Across the 86 unique dog-gooses frames, the mask-overlap check found 88 Faster R-CNN dog boxes on waterfowl in 62 frames and zero for SSDLite. The [separate class confusion check](../runs/ds4e-species-transfer-20261214T213357Z-qtKNZ8/analysis.md) covered 309 source frames per model in FP32 on the A100. Faster R-CNN labeled an annotated bird as a dog on seven mallard-fly frames and zero on the other two bird clips. SSDLite recorded zero on all three. The result failed the two-clip recurrence gate. Keep the existing detector defaults and identity acceptance gate.
7. The [input resolution screen](../runs/ds4e-detector-resolution-20261214T214733Z/analysis.md) compared 320 and 480 pixels across 659 matched development frames per arm in FP32 on the A100. SSDLite480 lost 23.74 HOTA points versus SSDLite320. Faster R-CNN480 gained 1.00 point versus SSDLite320 and lost 7.98 points versus Faster R-CNN320. Both 480-pixel candidates increased identity switches per 1,000 matches versus SSDLite320 and failed the offline screen. Keep the 320-pixel SSDLite default.
8. The [native Faster R-CNN screen](../runs/ds4e-native-detector-20261214T223801Z/analysis.md) passed on 659 matched development frames with a +14.65 point HOTA gain and 24.23 switches per 1,000 matches versus 28.57 for SSDLite320. Both frozen paced pairs gained 5.05 complete and 5.10 timely HOTA points with zero drops. The candidate failed the identity gate in both pairs, with 101.53 switches per 1,000 matches versus 45.96, and failed the relative p99 frame-age gate in the first pair. Keep SSDLite320 as the default.
9. The [native identity follow-up](../runs/ds4e-native-association-20261214T235604Z-0Ss1hS/analysis.md) found that 122 of 164 default native switches on the development stress replay involved an endpoint SSDLite missed, with 69 following an eligible-detection gap. Six-miss hidden retention reduced normalized switches by 13.6% on the ten-clip panel and 14.6% on stress, below the 20% gate. The [lower-score recovery replay](../runs/ds4e-native-recovery-20261215T000109Z-VjqxkF/analysis.md) preserved all high-score observations and failed both the switch-rate and unmatched-prediction gates on both panels.
10. The [paired-label follow-up](../runs/ds4e-paired-label-recovery-20261215T001638Z-QEM1Fj/analysis.md) traced unmatched native outputs after low-score recovery and tested measured output, six-miss retention and paired-label recovery. The final candidate passed the development gates, lowering stress switches per 1,000 matches from 69.17 to 54.13. On both frozen DS4E paced pairs it gained 9.12 complete and 9.16 timely HOTA points, passed both frame-age limits and captured all 1,800 frames without drops. It failed identity acceptance at 89.41 switches per 1,000 matches versus 45.96 for SSDLite320. On a [separate eight-clip transfer panel](../runs/ds4e-identity-transfer-preflight-20261215T002810Z-1HtBRq/analysis.md), it recorded 22.03 switches per 1,000 matches versus 22.73 for SSDLite320, with lower HOTA and more unmatched predictions. Keep SSDLite320 as the default.
11. A [blinded transfer box audit](../runs/ds4e-vehicle-box-audit-20261215T063512Z-FDJ6q5/analysis.md) found 16 real unscored vehicles among 29 sampled proposals. Adding four vehicle annotations on five fresh frames resolved four of the 18 unmatched outputs per native arm. Both output-only filters failed the identity bound. Hiding all predictions removed 22.4% of unmatched boxes on transfer and lost too many matches. The overlap-only filter preserved coverage and removed 1.0% of unmatched boxes on transfer.
12. A [three-of-four SSDLite cadence](../runs/ds4e-ssdlite-cadence-phase-20261215T105704Z-yDOPYJ/analysis.md) passed both offline development panels when it skipped the second frame of each block. It saved 25% of detector calls in both frozen paced pairs and gained 2.49 complete HOTA points. It failed match retention at 617 of 631 and raised p99 frame age by 7.33 and 6.95 ms, above the 3 ms limit. The fixed-image probe reproduced the slower calls at the same sampled SM clock. A [call-spacing follow-up](../runs/ds4e-ssdlite-call-spacing-20261215T122013Z-hpHN6P/analysis.md) reproduced the slowdown at even 22.5 Hz and observed less than a 1% cadence change in an isolated matrix multiply. Keep full SSDLite as the default.
13. The [SSDLite backbone CUDA graph](../runs/ds4e-ssdlite-backbone-graph-20261215T122245Z-IwinMg/analysis.md) preserved detector output across all 1,161 matched annotated frames and failed the full-rate latency gate. Fixed-image p95 rose by 17.7% and 17.9% in the two pairs. Three-of-four cadence p95 rose in one pair and fell in the other. The graph did not advance to paced video.
14. The [paced identity audit and short-gap recovery screen](../runs/ds4e-paced-identity-20261215T124015Z-q0Co3L/analysis.md) reconciled 119 switches in each paired-label paced trial. The best development variant kept all control matches and reduced stress switches from 133 to 119, below the 20% reduction gate. The confidence-weighted follow-up reached 119 and 126 switches and failed the same gate. Neither variant advanced to the frozen paced replay.
15. [Delayed geometry recovery](../runs/ds4e-gap-recovery-20261215T132254Z-RcQMxX/analysis.md) passed all three development panels and ran on both frozen DS4E paced pairs. The combined recovery candidate reduced the prior paired-label rate from 89.41 to 60.77 switches per 1,000 matches and gained 12.72 complete HOTA points versus SSDLite. Both pairs failed identity acceptance against SSDLite's 45.96 rate. The second pair also failed the relative p99 frame-age limit. Full FP32 SSDLite is the DS4E default.
16. The [SSDLite score-floor and weak recovery screen](../runs/ds4e-motion-return-20261215T223438Z-OovytJ/analysis.md) reproduced the default on 2,961 development frames. Two weak corrections cleared the HOTA gain requirement and exceeded the transfer unmatched prediction cap. Requiring the second correction to exceed 0.30 confidence met the unmatched cap and gained 1.70 HOTA points on transfer, short of the two-point gain required on two panels. The candidates stayed in offline development.
17. The [offline slowdown investigation](../runs/ds4e-offline-path-20261215T231406Z-0WhTlB/analysis.md) reproduced slow 720p calls with predecoded inputs. One OpenCV thread reduced offline mean detector time by 13.6% and 26.8%. It preserved complete tracking output on both frozen paced pairs and improved mean detector time by 6.6% and 5.6%, below the 10% benefit gate. Explicit byte upload passed both offline smoke pairs and one frozen paced pair. The other paced pair was 3.7% slower by mean detector time and dropped one frame, so the variant failed paced acceptance.
18. The [first-frame warmup study](../runs/ds4e-replay-warmup-20261215T234701Z-54kXOw/analysis.md) found that matching blank size alone left the startup delay. Preview warmup brought both byte-upload first calls under one frame period in the frozen comparison. With preview warmup in both arms, byte upload passed both paced pairs with 10.7% and 12.4% lower mean detector service, zero drops and identical tracking traces. An isolated nonempty batched NMS call accounted for most of the first-call delay in the short probe.
19. [DS4E CLI integration](../runs/ds4e-cli-byte-upload-20261216T000406Z-xLOP5O/analysis.md) exposes the accepted detector path through `--warmup-preview` and `--cuda-byte-upload`. Both two-minute paced pairs passed, with 10.7% and 10.9% lower mean detector time, zero drops and identical tracking traces. The separate local candidate wheel passed clean CPU replays and the packaged CUDA smoke.
20. The 0.1.1 [local wheel](local_release.md) built reproducibly on DS4E and passed clean offline Linux full and fixed mock replays.
21. The [C++ runtime](cpp_runtime.md) starts with an ONNX export of SSDLite320 and a port of the tracker. A C++ detector on ONNX Runtime follows. All three match the Python implementation on the local DAVIS clips. Next add TensorRT and evaluate on an autonomous driving dataset.

The [DS4E study protocol](ds4e_a100.md#focused-paced-experiments) records run commands and gates.

Phase 3 covers deployment, services, dashboard and public distribution subject to license review and authorization. Neither has a fixed milestone count or a promised completion date.
