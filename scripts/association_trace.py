"""Reconcile recorded CLEAR switches with the tracker's actual assignments."""

import argparse
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from study import sha, write

from perceptloop.core import Detection
from perceptloop.tracking import Tracker, _State, iou


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def gate_pairs(states, detections):
    """List the default tracker's class-gated overlaps in state order."""
    return [
        (iou(state["box"], detection.box), i, j)
        for i, state in enumerate(states)
        for j, detection in enumerate(detections)
        if state["label"] == detection.label
    ]


def check_assignment(states, pairs, actual):
    tracks = set()
    boxes = set()
    expected = {}
    for _, i, j in sorted((-x, i, j) for x, i, j in pairs if x >= 0.25):
        if i not in tracks and j not in boxes:
            tracks.add(i)
            boxes.add(j)
            expected[states[i]["id"]] = j
    if expected != actual:
        raise ValueError("Logged assignments disagree with the default overlap matcher")


def trace_frames(raw, expected, focus_frames, fps):
    tracker = Tracker()
    predicted = []
    assigned = {}
    order = {}
    predict = _State.predict
    correct = _State.correct

    def observe_prediction(state, dt, motion):
        predict(state, dt, motion)
        predicted.append(
            dict(
                id=state.id,
                label=state.last.label,
                box=state.box(),
                last_box=state.last.box,
                hits=state.hits,
                misses=state.misses,
            )
        )

    def observe_correction(state, detection, t):
        assigned[state.id] = order[id(detection)]
        correct(state, detection, t)

    focused = {}
    with (
        patch.object(_State, "predict", observe_prediction),
        patch.object(_State, "correct", observe_correction),
    ):
        for frame, (row, want) in enumerate(zip(raw, expected, strict=True)):
            if row["frame"] != frame or want["frame"] != frame:
                raise ValueError("Noncontiguous replay")
            detections = [
                Detection(tuple(d["box"]), d["label"], d["confidence"]) for d in row["detections"]
            ]
            predicted.clear()
            assigned.clear()
            order = {id(d): j for j, d in enumerate(detections)}
            tracks = tracker.update(frame / fps, detections)
            scored = [dict(id=t.id, box=list(t.box)) for t in tracks if t.label == row["label"]]
            if scored != want["tracks"]:
                raise ValueError(f"Default tracker output changed at frame {frame}")
            pairs = gate_pairs(predicted, detections)
            check_assignment(predicted, pairs, assigned)
            if frame in focus_frames:
                focused[frame] = dict(
                    predicted=predicted.copy(),
                    assigned=assigned.copy(),
                    overlaps=[
                        dict(
                            track=predicted[i]["id"], detection=j, iou=score, admitted=score >= 0.25
                        )
                        for score, i, j in pairs
                    ],
                    output={
                        t.id: dict(box=t.box, observed=t.observed, confirmed=t.confirmed)
                        for t in tracks
                    },
                )
    return focused


def classify(event, frames, raw, truth):
    before = event["frame"] - event["frames_since_match"]
    old = event["old_track"]
    context = []
    for frame in range(before + 1, event["frame"] + 1):
        state = frames[frame]
        target = next(tuple(t["box"]) for t in truth[frame]["tracks"] if t["id"] == event["target"])
        eligible = {
            j
            for j, d in enumerate(raw[frame]["detections"])
            if d["label"] == raw[frame]["label"] and iou(tuple(d["box"]), target) >= 0.5
        }
        if not eligible:
            raise ValueError("Expected an eligible observation throughout the switch interval")
        old_box = state["output"].get(old)
        overlap = [e for e in state["overlaps"] if e["track"] == old and e["detection"] in eligible]
        association = state["assigned"].get(old)
        if association in eligible:
            outcome = "assigned_target"
        elif not any(t["id"] == old for t in state["predicted"]):
            outcome = "track_already_absent"
        elif not any(e["admitted"] for e in overlap):
            outcome = "overlap_gate_rejection"
        elif association is not None:
            outcome = "assigned_other_detection"
        else:
            outcome = "eligible_pair_lost"
        scored_overlap = iou(old_box["box"], target) if old_box else None
        context.append(
            dict(
                frame=frame,
                outcome=outcome,
                eligible=sorted(eligible),
                selected_detection=association,
                scored_overlap=scored_overlap,
                observed=old_box["observed"] if old_box else None,
                raw_measurement_overlap=(
                    iou(tuple(raw[frame]["detections"][association]["box"]), target)
                    if association is not None
                    else None
                ),
            )
        )
    return event | {"association": context}


def report(source, output):
    manifest = json.loads((source / "manifest.json").read_text())
    baseline = source / "replay"
    replay = json.loads((baseline / "manifest.json").read_text())
    score = json.loads((baseline / "score.json").read_text())
    clip = manifest["clips"]["stress"]
    paths = dict(
        raw=source / "stress/raw.jsonl",
        truth=source / "stress/truth.jsonl",
        predictions=baseline / "stress.jsonl",
    )
    hashes = {k: sha(p) for k, p in paths.items()}
    if hashes != dict(
        raw=clip["raw_sha256"],
        truth=clip["truth_sha256"],
        predictions=replay["files"]["stress.jsonl"],
    ):
        raise ValueError("Changed stress observations or baseline predictions")
    data = {k: rows(p) for k, p in paths.items()}
    if any(len(frames) != clip["frames"] for frames in data.values()):
        raise ValueError("Incomplete stress input")
    events = [
        event
        for event in score["clips"]["stress"]["switches"]
        if not event["missing_detection_frames"] and not event["unannotated_frames"]
    ]
    if len(events) != score["switch_types"]["eligible_box_throughout"] or manifest["fps"] != 30:
        raise ValueError("Unexpected audit cohort")
    focus = {
        frame
        for event in events
        for frame in range(event["frame"] - event["frames_since_match"] + 1, event["frame"] + 1)
    }
    frames = trace_frames(data["raw"], data["predictions"], focus, manifest["fps"])
    traced = [classify(event, frames, data["raw"], data["truth"]) for event in events]
    reasons = Counter(event["association"][-1]["outcome"] for event in traced)
    failures = Counter(event["association"][0]["outcome"] for event in traced)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "trace.json", dict(events=traced, frames=frames))
    result = dict(
        inputs=hashes,
        source=str(source),
        switches=len(events),
        output_parity_frames=clip["frames"],
        outcome_at_switch=dict(reasons),
        outcome_at_first_frame_after_match=dict(failures),
        measurement_assigned_but_output_below_half=sum(
            event["association"][-1]["outcome"] == "assigned_target"
            and event["association"][-1]["scored_overlap"] < 0.5
            for event in traced
        ),
        tool_sha256=sha(Path(__file__)),
        tracker_sha256=sha(Path("src/perceptloop/tracking.py")),
    )
    write(output / "diagnosis.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.source, args.output)


if __name__ == "__main__":
    main()
