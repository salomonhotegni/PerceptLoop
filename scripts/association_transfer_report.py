"""Compare saved tracker scores on a separate development stress replay."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from association_score import clear_matches, rows, sha
from evaluate import metric_inputs


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(truth, predictions, raw, recorded, cycle_frames):
    data = metric_inputs(truth, predictions)
    clear, assignments = clear_matches(data)
    labels = [row["label"] for row in raw]
    if len(labels) != data["num_timesteps"]:
        raise ValueError("Missing source labels")
    scored = defaultdict(Counter)
    for frame, (label, similarity) in enumerate(
        zip(labels, data["similarity_scores"], strict=True)
    ):
        matches = assignments.get(frame, ())
        matched_predictions = {p for _, p in matches}
        scored[label]["matches"] += len(matches)
        for prediction in range(similarity.shape[1]):
            if prediction in matched_predictions:
                continue
            key = (
                "unmatched_with_target_overlap"
                if (similarity[:, prediction] >= 0.5).any()
                else "unmatched_without_target_overlap"
            )
            scored[label][key] += 1
    positions = Counter()
    for event in recorded["clips"]["stress"]["switches"]:
        label = labels[event["frame"]]
        scored[label]["switches"] += 1
        positions[label, event["frame"] % cycle_frames, event["target"] % 256] += 1
    totals = recorded["totals"]
    if any(totals[key] != clear[key] for key in ("CLR_TP", "CLR_FP", "CLR_FN", "IDSW")) or (
        sum(c["switches"] for c in scored.values()) != clear["IDSW"]
    ):
        raise ValueError("Saved scores disagree with the complete timeline")
    unmatched = dict(
        with_target_overlap=sum(c["unmatched_with_target_overlap"] for c in scored.values()),
        without_target_overlap=sum(c["unmatched_without_target_overlap"] for c in scored.values()),
    )
    if sum(unmatched.values()) != totals["CLR_FP"]:
        raise ValueError("Unmatched predictions disagree with CLEAR counts")
    return dict(
        model=recorded["model"],
        variant=recorded["variant"],
        HOTA=recorded["mean"]["HOTA"],
        IDF1=recorded["mean"]["IDF1"],
        matches=totals["CLR_TP"],
        unmatched=totals["CLR_FP"],
        switches=totals["IDSW"],
        switch_rate=recorded["switches_per_1000_matches"],
        switch_types=recorded["switch_types"],
        unmatched_by_overlap=unmatched,
        by_class={label: dict(v) for label, v in sorted(scored.items())},
        switch_positions=[
            dict(label=label, source_position=position, target=target, count=count)
            for (label, position, target), count in sorted(positions.items())
        ],
    )


def report(root):
    protocol = load(root / "protocol.json")
    cycle_frames = sum(protocol["source_frame_counts"].values())
    if cycle_frames <= 0:
        raise ValueError("The replay protocol requires positive source frame counts")
    ssd, faster = [load(root / name / "manifest.json") for name in ("ssdlite", "fasterrcnn")]
    if (
        not ssd["replay_sha256"]
        or ssd["replay_sha256"] != faster["replay_sha256"]
        or ssd["inputs"] != faster["inputs"]
        or list(ssd["inputs"]) != list(faster["inputs"])
        or ssd["fps"] != faster["fps"]
        or ssd["precision"] != faster["precision"]
        or ssd["confidence"] != faster["confidence"]
        or ssd["clips"]["stress"]["truth_sha256"] != faster["clips"]["stress"]["truth_sha256"]
    ):
        raise ValueError("Development captures do not use identical annotated inputs and settings")
    result = {}
    for key, name, variant, meta in (
        ("ssdlite", "ssdlite", "replay", ssd),
        ("fasterrcnn", "fasterrcnn", "replay", faster),
        ("motion_reset", "fasterrcnn", "reset_recovered_motion", faster),
    ):
        raw, truth = root / name / "stress/raw.jsonl", root / name / "stress/truth.jsonl"
        output = root / name / variant
        predictions = output / "stress.jsonl"
        stored = load(output / "score.json")
        replay = load(output / "manifest.json")
        original = meta["clips"]["stress"]
        if (
            sha(raw) != original["raw_sha256"]
            or sha(truth) != original["truth_sha256"]
            or sha(predictions) != replay["files"][predictions.name]
            or stored["model"] != name
            or stored["variant"] != variant
        ):
            raise ValueError(f"Changed inputs or replay for {key}")
        result[key] = summarize(truth, predictions, rows(raw), stored, cycle_frames)
    if min(row["matches"] for row in result.values()) <= 0:
        raise ValueError("Switch rates require matched observations for every configuration")
    return dict(
        frames=faster["clips"]["stress"]["frames"],
        cycle_frames=cycle_frames,
        results=result,
        higher_default_fasterrcnn_switch_rate=result["fasterrcnn"]["switch_rate"]
        > result["ssdlite"]["switch_rate"],
        motion_reset_rate_change=result["motion_reset"]["switch_rate"]
        - result["fasterrcnn"]["switch_rate"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, help="Write the report to a new path")
    args = parser.parse_args()
    result = report(args.root)
    with (args.output or args.root / "summary.json").open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
