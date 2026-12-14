"""Frozen paired restart validation on previously unused DAVIS sequences."""

import argparse
import json
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import yaml
from study import sha, write

from perceptloop.core import EXCLUDED, settings
from perceptloop.datasets import davis
from perceptloop.episodes import Episodes
from perceptloop.inference import SSDLite, doctor
from perceptloop.memory import ObjectMemory
from perceptloop.tracking import Track, Tracker, iou

# Ordered palette IDs chosen by inspecting masks before any predictions.
TARGETS = {
    "dogs-scale": ("dog", (1, 2)),
    "classic-car": ("car", (3,)),
    "kid-football": ("sports ball", (2,)),
    "longboard": ("backpack", (1,)),
    "schoolgirls": ("backpack", (4, 6)),
    "miami-surf": ("surfboard", (2, 4, 6)),
    "surf": ("surfboard", (1,)),
    "skate-park": ("skateboard", (2,)),
    "snowboard": ("snowboard", (1,)),
    "tennis": ("tennis racket", (2,)),
}
BOX_ONLY = {"pigs": ("pig", (1, 2, 3)), "gold-fish": ("fish", (1, 2, 3, 4, 5))}
ARCHIVE_SHA = "e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492"
PRIOR = (
    "davis5",
    "value6",
    "robust7",
    "realtime8",
    "motion9",
    "gallery11",
    "embeddings12",
    "adaptive13",
    "confidence14",
    "coverage15",
    "selective16",
    "selective16-interior",
    "crops17",
    "identity18",
    "retrieval19-final",
    "sustained20",
    "deadline21-final",
    "delivery22",
    "permanence23",
    "permanence23-controls",
)
FPS = 24
LENGTHS = (2, 6, 12)
REFERENCE = 16
GAP = 3600


def windows(count):
    starts = (0, count // 2, count - max(LENGTHS))
    if starts[1] < REFERENCE or starts[1] + max(LENGTHS) > starts[2]:
        raise ValueError("Overlapping windows")
    return [
        list(range(start, start + (REFERENCE if start == 0 else max(LENGTHS)))) for start in starts
    ]


def prepare(archive, temp):
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected archive digest")
    seqs = {}
    with ZipFile(archive) as z:
        names = set(z.namelist())
        for name, (label, ids) in (TARGETS | BOX_ONLY).items():
            if label in EXCLUDED:
                raise ValueError("Excluded object class")
            prefix = f"DAVIS/JPEGImages/480p/{name}/"
            count = sum(n.startswith(prefix) and n.endswith(".jpg") for n in names)
            windows(count)
            for directory, ext in (("JPEGImages", "jpg"), ("Annotations", "png")):
                folder = temp / directory / "480p" / name
                folder.mkdir(parents=True)
                for i in range(count):
                    file = f"{i:05d}.{ext}"
                    (folder / file).write_bytes(z.read(f"DAVIS/{directory}/480p/{name}/{file}"))
            seqs[name] = davis(temp, name, label, fps=FPS, ids=ids)
            if set().union(*seqs[name].truth) != set(ids):
                raise ValueError("Missing annotated instance")
    return seqs


def freeze(root, seqs, cfg, calibration):
    used = set()
    digests = set()
    prior_files = []
    for p in sorted(Path("configs/experiments").glob("*.yaml")):
        prior_files.append(p)
        spec = yaml.safe_load(p.read_text())
        for split in ("train", "val", "holdout"):
            used.update(spec.get(split, {}))
    for folder in PRIOR:
        for file in ("manifest.json", "evaluation.json", "training.json"):
            p = Path("runs") / folder / file
            if p.exists():
                prior_files.append(p)
                data = json.loads(p.read_text())
                if isinstance(data, list):
                    used.update(row[k] for row in data for k in ("reference", "query"))
                    continue
                inputs = data["inputs"]
                used.update(inputs)
                digests.update(v for v in inputs.values() if isinstance(v, str))
    check_split(seqs, used, digests)
    reference = json.loads(Path("runs/permanence23-controls/manifest.json").read_text())["files"]
    files = {str(p): sha(p) for p in [calibration, *sorted(Path("src/perceptloop").glob("*.py"))]}
    for p, digest in files.items():
        if not any(
            k.replace(chr(92), "/").endswith(Path(p).as_posix()) and v == digest
            for k, v in reference.items()
        ):
            raise ValueError(f"Milestone 23 policy changed: {p}")
    write(
        root / "manifest.json",
        dict(
            environment=doctor(),
            archive=ARCHIVE_SHA,
            files=files,
            script=sha(Path(__file__)),
            prior={str(p): sha(p) for p in prior_files},
            excluded=sorted(used),
            inputs={n: s.digest for n, s in seqs.items()},
            targets=TARGETS,
            controlled_only=BOX_ONLY,
            windows={n: windows(len(s.paths)) for n, s in seqs.items()},
            lengths=LENGTHS,
            fps=FPS,
            gap_s=GAP,
            policies=[asdict(replace(cfg, defer_identity=d)) for d in (False, True)],
            decision="Keep immediate unless deferred improves detector returns without lost pair coverage, new false links or reduced linked frames in any condition.",
        ),
    )


def check_split(seqs, used, digests):
    hashes = {s.digest for s in seqs.values()}
    if used.intersection(seqs) or hashes.intersection(digests) or len(hashes) != len(seqs):
        raise ValueError("Overlapping validation inputs")


def match(tracks, truth, label):
    # Assignment is one-to-one and only scores measured boxes.
    candidates = sorted(
        (-iou(s.measurement, box), uid, s.id)
        for uid, box in truth.items()
        for s in tracks
        if s.label == label and s.observed and s.measurement
    )
    result = {}
    for overlap, uid, tid in candidates:
        if -overlap >= 0.5 and uid not in result and tid not in result.values():
            result[uid] = tid
    return result


def read_image(seq, i):
    image = cv2.imread(str(seq.paths[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Unreadable frame")
    return image


def observe(store, cfg, seq, uid, indices, cache, lane, query):
    tracker = Tracker()
    memory = ObjectMemory(store, cfg)
    records = []
    with patch("perceptloop.memory.time") as clock:
        for j, i in enumerate(indices):
            image = read_image(seq, i)
            t = j / FPS
            clock.return_value = 1800000000 + GAP * int(query) + t
            box = seq.truth[i].get(uid)
            if lane == "detector":
                detections = cache[seq.name, i]
                tracks = tracker.update(t, detections)
            else:
                detections = []
                confidence = 0.50 if lane == "weak" and query and j < 2 else 0.95
                tracks = (
                    [Track(1, seq.label, box, confidence, True, True, 0, 0, 0, box)] if box else []
                )
            memory.update(t, image, tracks, True, detections=detections)
            tid = (
                match(tracks, seq.truth[i], seq.label).get(uid)
                if lane == "detector"
                else (1 if box else None)
            )
            oid = memory.links.get(tid)
            records.append(
                dict(
                    visible=bool(box),
                    matched=tid is not None,
                    oid=oid,
                    waited=any(w["track_id"] == tid for w in memory.last_waits),
                )
            )
    return records


def score(ref, query, positive):
    previous = next((x["oid"] for x in reversed(ref) if x["oid"] is not None), None)
    links = [(i, x["oid"]) for i, x in enumerate(query) if x["oid"] is not None]
    matched = [i for i, x in enumerate(query) if x["matched"]]
    supported = previous is not None and bool(links)
    same = supported and links[0][1] == previous
    reason = (
        "missing_reference"
        if previous is None
        else "no_measurement"
        if not matched
        else "unassigned"
        if not links
        else "linked"
        if same
        else "separate"
    )
    return dict(
        positive=positive,
        supported=supported,
        same=same,
        reason=reason,
        visible=sum(x["visible"] for x in query),
        measured=len(matched),
        linked=len(links),
        waits=sum(x["waited"] for x in query),
        delay_ms=1000 * links[0][0] / FPS if links else None,
        after_match_ms=1000 * (links[0][0] - matched[0]) / FPS if links else None,
        ever_same=previous is not None and any(oid == previous for _, oid in links),
    )


def evaluate(root, seqs, cfg, cache, lane):
    classes = defaultdict(list)
    for n, (label, ids) in (TARGETS if lane == "detector" else TARGETS | BOX_ONLY).items():
        classes[label].extend((n, i) for i in ids)
    rows = []
    for label, group in classes.items():
        for a, aid in group:
            with TemporaryDirectory(dir=root) as folder:
                path = Path(folder) / "ref.sqlite"
                with closing(Episodes(path, create=True)) as db:
                    ref = observe(
                        db, cfg, seqs[a], aid, windows(len(seqs[a].paths))[0], cache, lane, False
                    )
                with closing(Episodes(path, readonly=True)) as saved:
                    for b, bid in group:
                        for indices in windows(len(seqs[b].paths))[1:]:
                            with closing(Episodes(None, create=True)) as db:
                                saved.db.backup(db.db)
                                query = observe(db, cfg, seqs[b], bid, indices, cache, lane, True)
                            for length in LENGTHS:
                                rows.append(
                                    dict(
                                        label=label,
                                        reference=f"{a}/{aid}",
                                        query=f"{b}/{bid}",
                                        start=indices[0],
                                        frames=length,
                                        **score(ref, query[:length], (a, aid) == (b, bid)),
                                    )
                                )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("data/DAVIS-2017-trainval-480p.zip"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=False)
    calibration = Path("runs/confidence14/calibration.json")
    cfg = settings(
        "local_4gb",
        device=args.device,
        appearance="adaptive",
        long_reid_hours=2,
        robust_memory=True,
        fast_retrieval=True,
        match_calibration=str(calibration),
    )
    with TemporaryDirectory(dir=root) as folder:
        seqs = prepare(args.archive, Path(folder))
        freeze(root, seqs, cfg, calibration)
        print("Frozen", len(seqs), "sequences", flush=True)
        model = SSDLite(cfg)
        cache = {}
        for name in TARGETS:
            seq = seqs[name]
            for indices in windows(len(seq.paths)):
                for i in indices:
                    cache[name, i] = model.predict(read_image(seq, i))
                    if model.device != args.device:
                        raise RuntimeError("Device fallback")
        print(len(cache), "fixed detector calls", flush=True)
        for lane in ("detector", "boxes", "weak"):
            for deferred in (False, True):
                mode = "deferred" if deferred else "immediate"
                rows = evaluate(root, seqs, replace(cfg, defer_identity=deferred), cache, lane)
                write(root / f"{lane}-{mode}.json", rows)
                print(lane, mode, len(rows), flush=True)


if __name__ == "__main__":
    main()
