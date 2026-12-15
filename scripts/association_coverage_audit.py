"""Audit identity switches shared with or beyond an SSDLite control's coverage."""

import argparse
import json
from collections import Counter
from pathlib import Path

from association_score import clear_matches, rows, score, sha
from evaluate import metric_inputs


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def shared_observations(control, clip, replay):
    truth = control / clip / "truth.jsonl"
    pred = replay / f"{clip}.jsonl"
    truth_rows = rows(truth)
    _, matches = clear_matches(metric_inputs(truth, pred))
    return {
        (frame, truth_rows[frame]["tracks"][i]["id"])
        for frame, pairs in matches.items()
        for i, _ in pairs
    }


def switch_counts(scored, shared):
    counts = {
        "both_endpoints_shared": Counter(),
        "native_only_endpoint": Counter(),
    }
    for event in scored["switches"]:
        frame, target = event["frame"], event["target"]
        previous = frame - event["frames_since_match"]
        cohort = (
            "both_endpoints_shared"
            if {(previous, target), (frame, target)} <= shared
            else "native_only_endpoint"
        )
        counts[cohort]["switches"] += 1
        if event["missing_detection_frames"]:
            counts[cohort]["missing_eligible_box"] += 1
        elif event["unannotated_frames"]:
            counts[cohort]["annotation_gap"] += 1
        else:
            counts[cohort]["eligible_box_throughout"] += 1
        if event["previous_track_still_output"]:
            counts[cohort]["previous_track_still_output"] += 1
    return counts


def audit_panel(name, panel, gate, candidate_path):
    control, native = Path(panel["control"]), Path(panel["native"])
    manifests = [load(p / "manifest.json") for p in (control, native)]
    baseline_capture, native_capture = manifests
    control_replay = (
        candidate_path.parent / "stress-ssdlite-replay" if name == "stress" else control / "replay"
    )
    replay_paths = (control_replay, native / "replay", candidate_path)
    tracker_hash = sha(Path("src/perceptloop/tracking.py"))
    for replay, options in zip(
        replay_paths, ({}, {}, {"confirmed_miss_limit": 6, "hide_stale": True}), strict=True
    ):
        manifest = load(replay / "manifest.json")
        if manifest["tracker"] != tracker_hash or manifest["options"] != options:
            raise ValueError(f"Unexpected tracker or settings in {replay}")
    if (
        load(control_replay / "manifest.json")["files"]
        != load(control / "replay/manifest.json")["files"]
    ):
        raise ValueError(f"Archived SSDLite outputs changed on {name}")
    fields = ("inputs", "replay_sha256", "fps", "precision", "confidence", "tf32")
    if any(baseline_capture.get(k) != native_capture.get(k) for k in fields):
        raise ValueError(f"Unmatched captures on {name}")
    if panel.get("replay_sha256") != native_capture.get("replay_sha256"):
        raise ValueError(f"Expected replay digest changed on {name}")
    left, right = [manifest["clips"] for manifest in manifests]
    if (
        left.keys() != right.keys()
        or sum(clip["frames"] for clip in right.values()) != panel["frames"]
    ):
        raise ValueError(f"Incomplete measured clips on {name}")
    total_truth = 0
    for clip, info in right.items():
        fields = ("frames", "label", "truth_sha256", "source_sha256")
        if any(left[clip].get(k) != info.get(k) for k in fields):
            raise ValueError(f"Unmatched timeline or truth on {name}/{clip}")
        for folder in (control, native):
            raw = rows(folder / clip / "raw.jsonl")
            if len(raw) != info["frames"] or any(row["frame"] != i for i, row in enumerate(raw)):
                raise ValueError(f"Incomplete raw capture for {folder}/{clip}")
        truth = rows(native / clip / "truth.jsonl")
        total_truth += sum(len(frame["tracks"]) for frame in truth)
    baseline = score(control, "replay", control_replay)
    default = score(native, "replay")
    candidate = score(native, "dormant_six", candidate_path)

    annotated = {}
    for clip, current in default["clips"].items():
        shared = shared_observations(control, clip, control_replay)
        annotated[clip] = dict(
            control_matched_observations=len(shared),
            default=switch_counts(current, shared),
            dormant_six=switch_counts(candidate["clips"][clip], shared),
        )
    for mode, value in (("default", default), ("dormant_six", candidate)):
        audited = sum(
            bucket["switches"] for row in annotated.values() for bucket in row[mode].values()
        )
        if audited != value["totals"]["IDSW"]:
            raise ValueError(f"Unreconciled switch counts on {name}/{mode}")

    baseline_rate = baseline["switches_per_1000_matches"]
    default_rate = default["switches_per_1000_matches"]
    candidate_rate = candidate["switches_per_1000_matches"]
    if (
        min(
            baseline["totals"]["CLR_TP"], default["totals"]["CLR_TP"], candidate["totals"]["CLR_TP"]
        )
        <= 0
        or default_rate <= 0
    ):
        raise ValueError(f"Missing observations or switches for the development gate on {name}")
    checks = dict(
        switch_rate=candidate_rate
        <= default_rate * gate["maximum_switch_rate_fraction_of_control"],
        matches=candidate["totals"]["CLR_TP"]
        >= default["totals"]["CLR_TP"] * gate["minimum_match_fraction_of_control"],
        hota=candidate["mean"]["HOTA"] - default["mean"]["HOTA"] >= gate["minimum_hota_delta"],
        unmatched=(candidate["totals"]["CLR_FP"] - default["totals"]["CLR_FP"])
        <= total_truth * gate["maximum_extra_false_positives_per_ground_truth"],
    )
    if name == "stress" and gate["require_no_higher_switch_rate_than_ssdlite_on_stress"]:
        checks["ssdlite_switch_rate"] = candidate_rate <= baseline_rate
    return dict(
        ssd=baseline,
        default=default,
        dormant_six=candidate,
        switch_audit=annotated,
        ground_truth_observations=total_truth,
        checks=checks,
        advance=all(checks.values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Private run directory with the prespecified protocol"
    )
    args = parser.parse_args()
    protocol = load(args.root / "protocol.json")
    for path, digest in protocol["source_protocols_sha256"].items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Changed input manifest {path}")
    results = {
        name: audit_panel(name, panel, protocol["gate"], args.root / f"{name}-dormant-six")
        for name, panel in protocol["panel"].items()
    }
    advance = all(row["advance"] for row in results.values())
    with (args.root / "summary.json").open("x", encoding="utf-8") as out:
        json.dump(
            dict(protocol_sha256=sha(args.root / "protocol.json"), panels=results, advance=advance),
            out,
            indent=2,
            allow_nan=False,
        )
    print(json.dumps({name: row["checks"] for name, row in results.items()}, indent=2))


if __name__ == "__main__":
    main()
