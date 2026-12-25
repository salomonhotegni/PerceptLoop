"""Isolated paced trials on identical local video and file-backed histories."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

from calibration_data import sequences
from process_memory import run_sampled
from realtime import replay
from retrieval_cost import seed
from study import sha, write

from perceptloop.core import settings
from perceptloop.episodes import Episodes
from perceptloop.inference import doctor

CLIPS = ("bear", "boat", "horsejump-low", "sheep")
A100_STUDIES = {
    "memory": (600, [("fp32", 2)] * 2),
    "precision": (120, [("fp32", 2), ("fp16", 2), ("fp16", 2), ("fp32", 2)]),
    "queue": (120, [("fp16", 2), ("fp16", 4), ("fp16", 4), ("fp16", 2)]),
}


def a100_environment():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0):
        raise RuntimeError("The A100 study requires an accessible A100")
    if "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("The A100 study requires an accessible A100")
    return dict(
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        matmul_precision=torch.get_float32_matmul_precision(),
        torch_threads=torch.get_num_threads(),
    )


def verify(row, frames, device, fast):
    if (
        row["mode"] != "paced"
        or row["device"] != device
        or row["initial_device"] != device
        or row["captured"] != frames
        or row["pending"]
        or row["rendered"]
        or row["processed"] + row["dropped"] != frames
        or row["processed"] != row["inferred"] + row["skipped"]
        or row["inferred"] != row["accepted"] + row["stale"]
        or row["config"]["fast_retrieval"] != fast
        or not row["persistent"]
    ):
        raise RuntimeError("Incomplete trial or changed configuration")
    check_bounds(row["lifecycle"], row["config"], row.get("retrieval_cache"))


def check_bounds(snapshot, cfg, cache):
    if (
        snapshot["objects"] > cfg["memory_capacity"]
        or snapshot["events"] > cfg["history_capacity"]
        or snapshot["views"] > 16 * snapshot["objects"]
        or cache
        and (
            cache["objects"] > cfg["memory_capacity"]
            or cache["array_bytes"] > 4248 * cfg["memory_capacity"]
        )
    ):
        raise RuntimeError("Memory bound exceeded")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    study = parser.add_mutually_exclusive_group()
    study.add_argument(
        "--endurance",
        action="store_true",
        help="Run three ten-minute event trials on each device, starting with --device",
    )
    study.add_argument("--a100-study", choices=tuple(A100_STUDIES))
    parser.add_argument(
        "--deadline-study",
        type=int,
        metavar="MS",
        help="Compare cached baseline and deadline-aware scheduling at the same deadline",
    )
    parser.add_argument(
        "--event-study",
        action="store_true",
        help="With --deadline-study MS, compare frame polling with event delivery",
    )
    parser.add_argument(
        "--permanence-study",
        action="store_true",
        help="Compare immediate and deferred IDs under event delivery",
    )
    parser.add_argument("--data", type=Path, default=Path("data/DAVIS"))
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--calibration", type=Path, default=Path("runs/confidence14/calibration.json")
    )
    args = parser.parse_args()
    variants = []
    a100 = None
    if args.a100_study:
        if args.device != "cuda" or args.permanence_study or args.deadline_study not in (None, 200):
            parser.error("The A100 study uses CUDA, immediate assignment and a 200 ms deadline")
        if args.a100_study == "memory" and not Path("/proc/self/smaps_rollup").is_file():
            parser.error("The memory study requires Linux smaps_rollup")
        args.seconds, variants = A100_STUDIES[args.a100_study]
        args.deadline_study, args.event_study = 200, True
        a100 = a100_environment()
        checkpoint = Path(os.getenv("PERCEPTLOOP_CACHE", ".cache")) / (
            "checkpoints/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
        )
        a100["checkpoint_sha256"] = sha(checkpoint)
        if a100["checkpoint_sha256"] != (
            "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
        ):
            parser.error("The A100 study requires the verified SSDLite checkpoint")
    if args.endurance:
        if args.permanence_study or args.deadline_study not in (None, 200):
            parser.error("Endurance uses immediate assignment and a 200 ms deadline")
        args.seconds, args.pairs = 600, 3
        args.deadline_study, args.event_study = 200, True
    if not 10 <= args.seconds <= 1800 or not 1 <= args.pairs <= 10:
        parser.error("Use 10 to 1800 seconds and 1 to 10 pairs")
    if args.deadline_study is not None and not 1 <= args.deadline_study <= 60000:
        parser.error("Deadline must be 1 to 60000 ms")
    if args.permanence_study and not args.event_study:
        parser.error("--permanence-study requires --event-study")
    if args.event_study and not args.deadline_study:
        parser.error("--event-study requires --deadline-study MS")
    root = args.root
    root.mkdir(parents=True, exist_ok=False)
    seqs, _ = sequences(args.data, [(n,) for n in CLIPS])
    clips = [seqs[n] for n in CLIPS]
    config = dict(
        device=args.device,
        policy="resource",
        appearance="adaptive",
        async_inference=True,
        match_calibration=str(args.calibration),
        selective_recovery=True,
        robust_memory=True,
        # Keep the one-hour-old seed eligible across all pairs, including setup.
        long_reid_hours=2 + (2 * args.pairs * (args.seconds + 60)) // 3600,
        reid_seconds=2,
        memory_capacity=512,
        history_capacity=8192,
    )
    if variants:
        config.update(long_reid_hours=3)
    modes = ("scalar", "fast")
    if args.deadline_study:
        config.update(deadline_ms=args.deadline_study, fast_retrieval=True)
        modes = ("poll", "event") if args.event_study else ("baseline", "aware")
    if args.permanence_study:
        modes = ("event", "deferred")
    cfg = settings("local_4gb", **config)
    order = [mode for i in range(args.pairs) for mode in (modes[::-1] if i % 2 else modes)]
    devices = [args.device] * len(order)
    if args.endurance:
        other = "cpu" if args.device == "cuda" else "cuda"
        devices = [args.device, other, other, args.device, args.device, other]
        order = ["event"] * len(devices)
        print("Encoding 18000 frames", flush=True)
    if variants:
        devices = ["cuda"] * len(variants)
        order = ["event"] * len(variants)
        print(f"Encoding {30 * args.seconds} frames", flush=True)
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        video = folder / "paced.avi"
        truth, labels = replay(video, clips, 30, args.seconds)
        if args.deadline_study:
            write(root / "targets.json", dict(truth=truth, labels=labels))
        del truth, labels
        base = folder / "base.sqlite"
        with closing(Episodes(base, create=True)) as store:
            seed(store, cfg, 480, "miss")
            oldest = store.db.execute("SELECT min(updated) FROM identity_views").fetchone()[0]
            with store.db:
                for i, seq in enumerate(clips):
                    store.db.execute("UPDATE objects SET label=? WHERE id%4=?", (seq.label, i))
        files = [
            Path(__file__),
            Path("scripts/realtime.py"),
            Path("scripts/retrieval_cost.py"),
            args.calibration,
            *sorted(Path("src/perceptloop").glob("*.py")),
        ]
        extra = {}
        if variants:
            files.extend([Path("scripts/process_memory.py"), Path("scripts/a100_report.py")])
            extra.update(a100_study=args.a100_study, variants=variants, a100_environment=a100)
        write(
            root / "manifest.json",
            dict(
                environment=doctor(),
                inputs={s.name: s.digest for s in clips},
                video=sha(video),
                seed=sha(base),
                seconds=args.seconds,
                fps=30,
                order=order,
                devices=devices,
                endurance=args.endurance,
                deadline_study=args.deadline_study,
                event_study=args.event_study,
                permanence_study=args.permanence_study,
                device=args.device,
                files={str(p): sha(p) for p in files},
                **extra,
            ),
        )
        for i, mode in enumerate(order):
            device = devices[i]
            name = f"{i}-{device}-{mode}" if args.endurance or variants else f"{i}-{mode}"
            print("Starting", name, flush=True)
            db = folder / (name + ".sqlite")
            shutil.copyfile(base, db)
            fast = mode != "scalar"
            profile = folder / (name + ".yaml")
            aware = args.event_study or mode == "aware"
            event = mode in ("event", "deferred")
            variant = (
                dict(zip(("precision", "buffer"), variants[i], strict=True)) if variants else {}
            )
            write(
                profile,
                config
                | dict(
                    device=device,
                    fast_retrieval=fast,
                    deadline_aware=aware,
                    event_driven=event,
                    defer_identity=mode == "deferred",
                )
                | variant,
            )
            cmd = [
                sys.executable,
                "-m",
                "perceptloop",
                "benchmark",
                "--backend",
                "ssdlite",
                "--source",
                str(video),
                "--paced",
                "--config",
                str(profile),
                "--warmup",
                "5",
                "--db",
                str(db),
                "--trace",
                str(root / (name + ".jsonl")),
            ]
            with (root / (name + ".log")).open("x") as log:
                if variants:
                    write(root / (name + "-command.json"), cmd)
                if args.a100_study == "memory":
                    row = run_sampled(cmd, log, root / name)
                else:
                    row = json.loads(subprocess.check_output(cmd, text=True, stderr=log))
            if (
                row["config"]["deadline_aware"] != aware
                or row["config"]["event_driven"] != event
                or row["config"]["defer_identity"] != (mode == "deferred")
                or any(row["config"][key] != value for key, value in variant.items())
                or (variants and row["precision"] != variant["precision"])
            ):
                raise RuntimeError("Unexpected deadline mode")
            verify(row, args.seconds * 30, device, fast)
            if time() - oldest > cfg.long_reid_hours * 3600:
                raise RuntimeError("Seed left the matching horizon during the study")
            with closing(Episodes(db, readonly=True)) as store:
                if (
                    store.db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
                    or store.db.execute("PRAGMA foreign_key_check").fetchone()
                ):
                    raise RuntimeError("Invalid memory database")
                if args.endurance or variants:
                    counts = {
                        key: store.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                        for key, table in (
                            ("objects", "objects"),
                            ("events", "events"),
                            ("views", "identity_views"),
                        )
                    }
                    maximum = (
                        store.db.execute(
                            "SELECT max(n) FROM (SELECT count(*) n FROM identity_views GROUP BY object_id)"
                        ).fetchone()[0]
                        or 0
                    )
                    if maximum > 16 or any(row["lifecycle"][key] != n for key, n in counts.items()):
                        raise RuntimeError("Reopened database disagrees with final snapshot")
                    row["storage_audit"] = dict(
                        counts=counts,
                        max_views=maximum,
                        integrity="ok",
                        sequences=dict(store.db.execute("SELECT name,seq FROM sqlite_sequence")),
                    )
            write(root / (name + ".json"), row)
            print(
                name,
                row["processed"],
                row["dropped"],
                row["stale"],
                row.get("retrieval_cache"),
                flush=True,
            )


if __name__ == "__main__":
    main()
