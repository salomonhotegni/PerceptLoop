# Research plan

This is the original plan. The project has since grown to include event narration, questions answered by a language model, a [C++ runtime](cpp_runtime.md), and evaluation on [driving](kitti.md) and [indoor](indoor.md) video. The [roadmap](development_roadmap.md) records what was done.

Can memory reliability improve tracking and discovery at a fixed measured inference budget beyond motion and tracker uncertainty alone? This is a hypothesis. No novelty is claimed.

Initial reference points are [Deep Feature Flow](https://arxiv.org/abs/1611.07715) for keyframe feature propagation, [ByteTrack](https://arxiv.org/abs/2110.06864) for associating low-confidence observations and [XMem](https://arxiv.org/abs/2207.07115) for long-video segmentation memory. These address different tasks. A direct scheduling comparison still requires a common detector, action set and cost definition.

Before designing the policy, review adaptive keyframe selection, feature propagation, tracking by detection, long-term video memory and object retrieval. Record which decisions, signals, datasets and costs each method uses. Reproduce the closest feasible comparator and state differences.

1. Calibrate per-action cost by resolution and device. Establish every-frame and fixed-period controls. Sweep thresholds for motion and track uncertainty with a common maximum elapsed refresh time.
2. Add memory age, appearance agreement and identity ambiguity. Trigger detection on novelty or stale evidence. Test whether memory reduces switches without increasing missed entries in static scenes. Independently ablate each signal and the refresh guard. Include a pressure-aware variant using queue occupancy, service-time estimates and free memory.
3. Freeze development splits before evaluation. Use permitted COCO subsets for detector calibration, MOT17 sequences for association and TAO or annotated consented clips for disappearance and re-entry. Keep source scenes and identities disjoint where applicable. Document excluded labels, annotation gaps and licensing. Never infer recognition quality from synthetic throughput fixtures.
4. Compare at matched wall-time compute per source second or matched accuracy with the same tracker, detector and operating conditions. Report HOTA, IDF1, switches, missed entries, event delay, retrieval precision at k and false merges alongside resource metrics. Bootstrap paired differences by sequence. Show nondominated operating points and failure examples. Reserve learned policies for held-out evaluation after heuristic baselines and an A100 cost study.
