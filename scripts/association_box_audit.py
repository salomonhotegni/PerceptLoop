"""Prepare and aggregate a blinded review of unmatched development boxes."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from association_score import clear_matches, rows, sha
from evaluate import metric_inputs

ARMS = (("ssdlite", "replay"), ("fasterrcnn", "replay"), ("fasterrcnn", "reset_recovered_motion"))
FRAMES_PER_CLIP = 8
CLASSES = ("unscored_object", "scored_localization", "wrong_class_or_background", "uncertain")
WIDTH, HEIGHT = 854, 480
TARGET_COLOR = (30, 200, 30)
PROPOSAL_COLOR = (40, 165, 255)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def sample_frames(counts):
    selected = {}
    start = 0
    for name, count in counts.items():
        if count < FRAMES_PER_CLIP:
            raise ValueError(f"Not enough distinct source frames in {name}")
        for i in range(FRAMES_PER_CLIP):
            frame = (2 * i + 1) * count // (2 * FRAMES_PER_CLIP)
            selected[start + frame] = name, frame
        start += count
    return selected


def proposals(root, selected):
    result = defaultdict(set)
    inputs = {}
    truth = root / "ssdlite/stress/truth.jsonl"
    for model, variant in ARMS:
        source = root / model
        manifest = load(source / "manifest.json")
        directory = source / variant
        predictions = directory / "stress.jsonl"
        raw = source / "stress/raw.jsonl"
        digests = {str(p): sha(p) for p in (truth, raw, predictions)}
        if (
            digests[str(truth)] != manifest["clips"]["stress"]["truth_sha256"]
            or digests[str(raw)] != manifest["clips"]["stress"]["raw_sha256"]
            or digests[str(predictions)]
            != load(directory / "manifest.json")["files"][predictions.name]
        ):
            raise ValueError(f"Changed observations or prediction timeline for {model}/{variant}")
        inputs.update(digests)
        data = metric_inputs(truth, predictions)
        _, matches = clear_matches(data)
        output = rows(predictions)
        for frame in selected:
            used = {p for _, p in matches.get(frame, ())}
            for index, track in enumerate(output[frame]["tracks"]):
                if (
                    index not in used
                    and not (data["similarity_scores"][frame][:, index] >= 0.5).any()
                ):
                    result[frame, tuple(track["box"])].add(f"{model}/{variant}")
    return result, inputs


def image_path(data, clip, local_frame):
    return data / "JPEGImages" / "480p" / clip / f"{local_frame:05d}.jpg"


def verify_sequence(data, clip, count, digest):
    aggregate = hashlib.sha256()
    for directory, extension in (("JPEGImages", "jpg"), ("Annotations", "png")):
        for frame in range(count):
            path = data / directory / "480p" / clip / f"{frame:05d}.{extension}"
            aggregate.update(bytes.fromhex(sha(path)))
    if aggregate.hexdigest() != digest:
        raise ValueError(f"Changed audit source for {clip}")


def draw_box(image, box, color):
    left, top, right, bottom = (round(value) for value in box)
    cv2.rectangle(image, (left, top), (right, bottom), color, 3)


def labelled_tile(image, label, size):
    thumbnail = cv2.resize(image, size)
    tile = cv2.copyMakeBorder(thumbnail, 27, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(tile, label, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
    return tile


def sheet(tiles, path, columns):
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)])
    if not cv2.imwrite(str(path), grid):
        raise ValueError(f"Could not write {path}")


def prepare(root, data, output):
    protocol = load(root / "protocol.json")
    manifest = load(root / "ssdlite/manifest.json")
    counts = protocol["source_frame_counts"]
    if list(counts) != list(manifest["inputs"]):
        raise ValueError("Audit clips differ from the capture order")
    selected = sample_frames(counts)
    options, inputs = proposals(root, selected)
    truth, raw = (rows(root / "ssdlite/stress" / name) for name in ("truth.jsonl", "raw.jsonl"))
    images, frames = {}, {}
    for clip, count in counts.items():
        verify_sequence(data, clip, count, manifest["inputs"][clip])
    output.mkdir(parents=True, exist_ok=False)
    for frame, (clip, local_frame) in selected.items():
        path = image_path(data, clip, local_frame)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        images[frame] = cv2.resize(image, (WIDTH, HEIGHT))
        frames[frame] = dict(
            clip=clip,
            source_frame=local_frame,
            label=raw[frame]["label"],
            image_sha256=sha(path),
            targets=[t["box"] for t in truth[frame]["tracks"]],
        )
    for clip in counts:
        frame_tiles = [
            labelled_tile(images[i], f"{i:03d} {frames[i]['label']}", (427, 240))
            for i, (name, _) in selected.items()
            if name == clip
        ]
        sheet(frame_tiles, output / f"frames-{clip}.jpg", 2)
    cases = {}
    tiles = []
    for i, ((frame, box), owners) in enumerate(sorted(options.items()), 1):
        key = f"P{i:03d}"
        cases[key] = dict(frame=frame, box=box, arms=sorted(owners))
        image = images[frame].copy()
        for target in frames[frame]["targets"]:
            draw_box(image, target, TARGET_COLOR)
        draw_box(image, box, PROPOSAL_COLOR)
        x1, y1, x2, y2 = box
        padding = max(55, max(x2 - x1, y2 - y1) // 2)
        crop = image[
            max(0, y1 - padding) : min(HEIGHT, y2 + padding),
            max(0, x1 - padding) : min(WIDTH, x2 + padding),
        ]
        detail = crop if crop.size else image
        title = f"{key} {frames[frame]['label']} frame {frame:03d}"
        tiles.append(
            np.vstack(
                (
                    labelled_tile(image, title, (285, 160)),
                    labelled_tile(detail, "Detail", (285, 160)),
                )
            )
        )
    for start in range(0, len(tiles), 9):
        sheet(tiles[start : start + 9], output / f"proposals-{start // 9 + 1:02d}.jpg", 3)
    write(output / "plan.json", dict(source=str(root), inputs=inputs, frames=frames, cases=cases))
    print(f"Prepared {len(frames)} source frames and {len(cases)} blind proposal cases")


def summarize(output, review):
    plan_path = output / "plan.json"
    plan = load(plan_path)
    reviewed = load(review)
    if reviewed["plan_sha256"] != sha(plan_path):
        raise ValueError("Review does not match the sampled proposal plan")
    labels = reviewed["cases"]
    if labels.keys() != plan["cases"].keys() or any(v not in CLASSES for v in labels.values()):
        raise ValueError("Every proposal needs exactly one valid adjudication")
    inventory = reviewed["frames"]
    if inventory.keys() != plan["frames"].keys() or any(
        type(c.get(k)) is not int or c[k] < 0
        for c in inventory.values()
        for k in ("clear_objects", "uncertain_objects")
    ):
        raise ValueError("Every source frame needs a clear and uncertain object count")
    totals = defaultdict(Counter)
    for key, case in plan["cases"].items():
        for arm in case["arms"]:
            totals[arm][labels[key]] += 1
    report = dict(
        frames=len(inventory),
        proposals=len(labels),
        frames_with_more_clear_objects_than_scored=sum(
            c["clear_objects"] > len(plan["frames"][i]["targets"]) for i, c in inventory.items()
        ),
        per_arm={
            f"{model}/{variant}": dict(totals[f"{model}/{variant}"]) for model, variant in ARMS
        },
        plan_sha256=sha(plan_path),
        review_sha256=sha(review),
    )
    write(output / "summary.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare")
    prep.add_argument("root", type=Path)
    prep.add_argument("data", type=Path)
    prep.add_argument("output", type=Path)
    summary = stages.add_parser("summarize")
    summary.add_argument("output", type=Path)
    summary.add_argument("review", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.root, args.data, args.output)
    else:
        summarize(args.output, args.review)


if __name__ == "__main__":
    main()
