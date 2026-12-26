"""Compare detectors and tracking options on indoor videos of Perception Test.

`fetch` picks videos by a fixed random rule and downloads only those out of the 70 GB archive.
The camera is fixed in them, or moving with `--moving-camera`.
`run` processes them with the memory policy, a database and narration. `score` compares the
confirmed tracks and memory objects with the labelled boxes, about one frame per second.

Not every object is labelled, so the share of tracks that match a label is a lower bound on
precision. Data: Google DeepMind, CC BY 4.0, https://github.com/google-deepmind/perception_test
"""

import argparse
import bz2
import io
import json
import random
import re
import struct
import urllib.request
import zipfile
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from perceptloop.tracking import iou

URL = "https://storage.googleapis.com/dm-perception-test/zip_data/"
SAME = """bottle book chair bowl spoon fork knife apple banana orange laptop bed scissors
refrigerator oven mouse keyboard clock vase backpack toothbrush sandwich carrot microwave toaster
sink toilet umbrella suitcase cake pizza broccoli cup couch tv remote handbag tie""".split()
# Labels of the dataset and the COCO classes that count as right for them. People are left out
# because PerceptLoop keeps no memory of them.
CLASSES = {name: {name} for name in SAME} | {
    "glass": {"cup", "wine glass"},
    "mug": {"cup"},
    "water-bottle": {"bottle"},
    "books": {"book"},
    "sofa": {"couch"},
    "remote-control": {"remote"},
    "television": {"tv"},
    "mobile-phone": {"cell phone"},
    "mobile": {"cell phone"},
    "phone": {"cell phone"},
    "potted-plant": {"potted plant"},
    "fridge": {"refrigerator"},
    "wall-clock": {"clock"},
    "teddy-bear": {"teddy bear"},
    "hairdryer": {"hair drier"},
    "purse": {"handbag"},
    "ball": {"sports ball"},
}


# Narration lines that introduce a memory object.
ARRIVAL = re.compile(r"#(\d+) (?:appeared|reappeared|may have returned|is back)")


def objects(video: dict) -> Iterator[tuple[dict, set[str]]]:
    for item in video["object_tracking"]:
        if names := CLASSES.get(item["label"].lower()):
            yield item, names


class Remote(io.RawIOBase):
    """A file on a web server, read in ranges."""

    def __init__(self, url: str) -> None:
        self.url, self.at = url, 0
        with self.open(0, 0) as response:
            self.size = int(response.headers["Content-Range"].split("/")[1])

    def open(self, first: int, last: int):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        return urllib.request.urlopen(request, timeout=120)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = (0, self.at, self.size)[whence] + offset
        return self.at

    def readinto(self, buffer) -> int:
        if self.at >= self.size or not len(buffer):
            return 0
        with self.open(self.at, min(self.size, self.at + len(buffer)) - 1) as response:
            data = response.read()
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


def fetch(args: argparse.Namespace) -> None:
    videos = args.data / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    labels = args.data / "valid_annotations.zip"
    if not labels.exists():
        with urllib.request.urlopen(URL + labels.name, timeout=300) as response:
            labels.write_bytes(response.read())
    data = json.loads(zipfile.ZipFile(labels).read("all_valid.json"))
    used = set(json.loads((args.exclude / "chosen.json").read_text())) if args.exclude else set()
    eligible = sorted(
        k
        for k, v in data.items()
        if k not in used
        and v["metadata"]["is_camera_moving"] == args.moving_camera
        and sum(len(o["frame_ids"]) >= 5 for o, _ in objects(v)) >= 3
    )
    chosen = sorted(random.Random(0).sample(eligible, args.count))
    (args.data / "chosen.json").write_text(json.dumps({k: data[k] for k in chosen}))
    remote = Remote(URL + "valid_videos.zip")
    with zipfile.ZipFile(io.BufferedReader(remote, 1 << 20)) as archive:
        entries = {Path(i.filename).stem: i for i in archive.infolist()}

    def get(name: str) -> None:
        entry, path = entries[name], videos / f"{name}.mp4"
        if path.exists():
            return
        start = entry.header_offset
        with remote.open(start, start + entry.compress_size + 2000) as response:
            raw = response.read()
        skip = 30 + sum(struct.unpack("<HH", raw[26:30]))
        packed = raw[skip : skip + entry.compress_size]
        unpack = {0: bytes, 8: lambda b: zlib.decompress(b, -15), 12: bz2.decompress}
        content = unpack[entry.compress_type](packed)
        if zlib.crc32(content) != entry.CRC:
            raise ValueError(f"{name} is damaged")
        path.write_bytes(content)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, chosen))
    print(f"{len(chosen)} of {len(eligible)} eligible videos")


def run(args: argparse.Namespace) -> None:
    from perceptloop.core import settings
    from perceptloop.inference import SSDLite
    from perceptloop.pipeline import run as process
    from perceptloop.rfdetr import RFDETR
    from perceptloop.yolox import YOLOX

    cfg = settings(
        "cpu",
        device=args.device,
        policy="memory",
        keep_confidence=args.keep_confidence,
        fixed_camera=args.fixed_camera,
    )
    if args.backend in ("ssdlite", "rfdetr-m"):
        detector = (SSDLite if args.backend == "ssdlite" else RFDETR)(cfg)
    else:
        detector = YOLOX(cfg, args.backend.removeprefix("yolox-"))
    out = args.output / args.name
    out.mkdir(parents=True, exist_ok=True)
    shard, shards = map(int, args.shard.split("/"))
    for k in sorted(json.loads((args.data / "chosen.json").read_text()))[shard::shards]:
        files = {n: out / f"{k}.{s}" for n, s in (("trace", "jsonl"), ("narrate", "txt"))}
        source = str(args.data / "videos" / f"{k}.mp4")
        process(source, cfg, detector, offline=True, headless=True, db=out / f"{k}.sqlite", **files)


def count(video: dict, rows: dict[int, dict], lines: list[str]) -> Counter:
    """Totals of one video. rows are trace rows by frame number."""
    height, width = video["metadata"]["resolution"]
    truth, known = defaultdict(list), set()
    for item, names in objects(video):
        known |= names
        for (x, y, r, b), frame in zip(item["bounding_boxes"], item["frame_ids"], strict=True):
            box = (x * width, y * height, r * width, b * height)
            if box[2] - box[0] > 1 and box[3] - box[1] > 1 and frame in rows:
                truth[frame].append((item["id"], names, box))
    c: Counter = Counter()
    seen: dict[str, dict] = {"id": defaultdict(list), "object_id": defaultdict(list)}
    for frame, labels in truth.items():
        tracks = [
            t
            for t in rows[frame]["tracks"]
            if t["confirmed"] and not t["misses"] and t["label"] in known
        ]
        c.update(labels=len(labels), tracks=len(tracks))
        pairs = sorted(
            (
                (iou(box, t["box"]), i, j)
                for i, (_, names, box) in enumerate(labels)
                for j, t in enumerate(tracks)
                if t["label"] in names
            ),
            reverse=True,
        )
        used_labels, used_tracks = set(), set()
        for score, i, j in pairs:
            if score >= 0.5 and i not in used_labels and j not in used_tracks:
                used_labels.add(i)
                used_tracks.add(j)
                for key, by_object in seen.items():
                    if tracks[j].get(key) is not None:
                        by_object[labels[i][0]].append(tracks[j][key])
        c["found"] += len(used_labels)
    for key, by_object in seen.items():
        c[f"{key}_objects"] = len(by_object)
        c[f"{key}_ids"] = sum(len(set(v)) for v in by_object.values())
        c[f"{key}_frames"] = sum(map(len, by_object.values()))
        c[f"{key}_main"] = sum(Counter(v).most_common(1)[0][1] for v in by_object.values())
    owners = defaultdict(list)
    announced = {int(m[1]) for line in lines if (m := ARRIVAL.search(line))}
    for item, ids in seen["object_id"].items():
        for i in ids:
            owners[i].append(item)
        if len(ids) >= 3:
            c["steady"] += 1
            c["steady_announced"] += not announced.isdisjoint(ids)
    c["memory_ids"] = len(owners)
    c["joined_ids"] = sum(len(set(v)) > 1 for v in owners.values())
    c["lines"], c["seconds"] = len(lines), len(rows) / video["metadata"]["frame_rate"]
    return c


def summary(counts: Iterable[Counter]) -> dict[str, float]:
    c: Counter = Counter()
    for item in counts:
        c.update(item)

    def ratio(a: str, b: str, scale: float = 1) -> float:
        return scale * c[a] / c[b] if c[b] else 0.0

    return {
        "found_pct": ratio("found", "labels", 100),
        "matching_pct": ratio("found", "tracks", 100),
        "track_ids_per_object": ratio("id_ids", "id_objects"),
        "memory_ids_per_object": ratio("object_id_ids", "object_id_objects"),
        "same_memory_id_pct": ratio("object_id_main", "object_id_frames", 100),
        "joined_ids_pct": ratio("joined_ids", "memory_ids", 100),
        "announced_pct": ratio("steady_announced", "steady", 100),
        "lines_per_minute": ratio("lines", "seconds", 60),
    }


def _count(job: tuple[Path, str, dict]) -> Counter:
    folder, name, video = job
    with (folder / f"{name}.jsonl").open() as f:
        rows = {row["frame"]: row for row in map(json.loads, f)}
    return count(video, rows, (folder / f"{name}.txt").read_text().splitlines())


def score(args: argparse.Namespace) -> None:
    data = json.loads((args.data / "chosen.json").read_text())
    names = sorted(data)
    with ProcessPoolExecutor(args.jobs) as pool:
        totals = {
            arm: list(pool.map(_count, [(args.output / arm, n, data[n]) for n in names]))
            for arm in args.names
        }
    draws = np.random.default_rng(0).integers(0, len(names), (500, len(names)))
    resampled = {a: [summary(t[i] for i in d) for d in draws] for a, t in totals.items()}
    differences = {}
    for a, b in combinations(args.names, 2):
        rows = list(zip(resampled[a], resampled[b], strict=True))
        differences[f"{b} minus {a}"] = {
            m: [float(q) for q in np.percentile([y[m] - x[m] for x, y in rows], (2.5, 97.5))]
            for m in rows[0][0]
        }
    report = {"videos": len(names), "results": {a: summary(t) for a, t in totals.items()}}
    print(json.dumps(report | {"difference_95_percent_interval": differences}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("fetch", help="download the labels and the chosen videos")
    p.add_argument("data", type=Path)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--exclude", type=Path, help="data folder whose videos must not be drawn again")
    p.add_argument("--moving-camera", action="store_true", help="draw videos with a moving camera")
    p = commands.add_parser("run", help="process the videos with one setup")
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("name")
    p.add_argument("--backend", default="ssdlite")
    p.add_argument("--keep-confidence", type=float)
    p.add_argument("--fixed-camera", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--shard", default="0/1", help="for example 0/4 for the first of four parts")
    p = commands.add_parser("score", help="score and compare setups")
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    {"fetch": fetch, "run": run, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
