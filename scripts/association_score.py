"""Score frozen tracker replays and reconcile switch diagnostics with TrackEval CLEAR."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from evaluate import metric_inputs, overlap
from trackeval.metrics import CLEAR, HOTA, Identity, clear


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def clear_matches(data):
    """Record the assignments made by the installed CLEAR matcher."""
    frames = iter(
        i
        for i, (g, p) in enumerate(zip(data["gt_ids"], data["tracker_ids"], strict=True))
        if len(g) and len(p)
    )
    assignments = {}
    solve = clear.linear_sum_assignment

    def record(cost):
        frame = next(frames)
        truth, tracks = solve(cost)
        assignments[frame] = [
            (int(g), int(p))
            for g, p in zip(truth, tracks, strict=True)
            if -cost[g, p] > np.finfo(float).eps
        ]
        return truth, tracks

    config = {"PRINT_CONFIG": False, "THRESHOLD": 0.5}
    with patch.object(clear, "linear_sum_assignment", side_effect=record):
        score = CLEAR(config).eval_sequence(data)
    if sum(map(len, assignments.values())) != score["CLR_TP"]:
        raise ValueError("Logged assignments disagree with CLEAR match count")
    return score, assignments


def diagnose(truth, predictions, raw, assignments, label):
    prior = {}
    switches = []
    candidates = []
    for row in raw:
        boxes = [d["box"] for d in row["detections"] if d["label"] == row.get("label", label)]
        candidates.append(np.asarray(boxes, dtype=float).reshape(-1, 4))
    target_boxes = [{t["id"]: t["box"] for t in frame["tracks"]} for frame in truth]
    for frame, matches in assignments.items():
        for g, p in matches:
            target = truth[frame]["tracks"][g]["id"]
            track = predictions[frame]["tracks"][p]["id"]
            earlier = prior.get(target)
            prior[target] = (frame, track)
            if earlier is None or earlier[1] == track:
                continue
            previous, old_track = earlier
            missing = []
            annotated = 0
            current_boxes = 0
            for i in range(previous + 1, frame + 1):
                box = target_boxes[i].get(target)
                if box is None:
                    continue
                count = int((overlap(np.asarray([box]), candidates[i]) >= 0.5).sum())
                annotated += 1
                if not count:
                    missing.append(i)
                if i == frame:
                    current_boxes = count
            switches.append(
                dict(
                    frame=frame,
                    target=target,
                    old_track=old_track,
                    new_track=track,
                    frames_since_match=frame - previous,
                    missing_detection_frames=missing,
                    unannotated_frames=frame - previous - annotated,
                    eligible_boxes_at_switch=current_boxes,
                    previous_track_still_output=any(
                        t["id"] == old_track for t in predictions[frame]["tracks"]
                    ),
                )
            )
    return switches


def score(root, variant, output=None):
    manifest = json.loads((root / "manifest.json").read_text())
    output = output or root / variant
    replay = json.loads((output / "manifest.json").read_text())
    clips = {}
    for name, info in manifest["clips"].items():
        raw, truth, pred = (
            root / name / "raw.jsonl",
            root / name / "truth.jsonl",
            output / f"{name}.jsonl",
        )
        if (
            sha(raw) != info["raw_sha256"]
            or sha(truth) != info["truth_sha256"]
            or sha(pred) != replay["files"][pred.name]
        ):
            raise ValueError(f"Changed inputs or replay for {name}")
        data = metric_inputs(truth, pred)
        clear_score, assignments = clear_matches(data)
        switches = diagnose(rows(truth), rows(pred), rows(raw), assignments, info["label"])
        if len(switches) != clear_score["IDSW"]:
            raise ValueError(f"Switch diagnostics disagree with CLEAR on {name}")
        hota = HOTA().eval_sequence(data)
        identity = Identity({"PRINT_CONFIG": False, "THRESHOLD": 0.5}).eval_sequence(data)
        clips[name] = dict(
            HOTA=float(np.mean(hota["HOTA"])),
            AssA=float(np.mean(hota["AssA"])),
            IDF1=float(identity["IDF1"]),
            **{k: int(clear_score[k]) for k in ("CLR_TP", "CLR_FP", "CLR_FN", "IDSW", "Frag")},
            switches=switches,
        )
    totals = {
        k: sum(clip[k] for clip in clips.values())
        for k in ("CLR_TP", "CLR_FP", "CLR_FN", "IDSW", "Frag")
    }
    switch_types = Counter()
    for clip in clips.values():
        for event in clip["switches"]:
            if event["missing_detection_frames"]:
                switch_types["missing_eligible_box"] += 1
            elif event["unannotated_frames"]:
                switch_types["annotation_gap"] += 1
            else:
                switch_types["eligible_box_throughout"] += 1
    return dict(
        model=manifest["model"],
        variant=variant,
        clips=clips,
        totals=totals,
        mean={
            k: float(np.mean([clip[k] for clip in clips.values()]))
            for k in ("HOTA", "AssA", "IDF1")
        },
        switches_per_1000_matches=1000 * totals["IDSW"] / max(1, totals["CLR_TP"]),
        switch_types=dict(switch_types),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--variant", default="replay")
    parser.add_argument("--output", type=Path, help="Read and score a separate replay directory")
    args = parser.parse_args()
    output = args.output or args.root / args.variant
    result = score(args.root, args.variant, output)
    with (output / "score.json").open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k != "clips"}, indent=2))


if __name__ == "__main__":
    main()
