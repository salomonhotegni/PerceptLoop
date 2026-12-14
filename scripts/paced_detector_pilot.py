"""Check the full-inference detector candidate on one matched paced replay."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from association_study import VARIANTS
from detector_pilot import CHECKPOINTS, NATIVE_FASTER_RCNN_CHECKPOINT, Candidate, sequences
from realtime import replay, save, timeline
from study import sha, write

from perceptloop.core import settings
from perceptloop.inference import SSDLite, doctor
from perceptloop.pipeline import run
from perceptloop.tracking import Tracker

ORDER = ("ssdlite", "fasterrcnn", "fasterrcnn", "ssdlite")
FPS = 30
SECONDS = 60


def trial(root, video, evaluator, index, variant=None, *, order=ORDER):
    name = order[index]
    cfg = settings("local_4gb", device="cuda", precision="fp32", tracking=True, policy="full")
    model = SSDLite(cfg) if name == "ssdlite" else Candidate(name, cfg)
    folder = root / str(index)
    score = folder / "score"
    score.mkdir(parents=True)
    trace = folder / "trace.jsonl"
    tracking = (
        patch("perceptloop.pipeline.Tracker", partial(Tracker, **VARIANTS[variant]))
        if variant and name == "fasterrcnn"
        else nullcontext()
    )
    with tracking:
        result = run(str(video), cfg, model, offline=False, headless=True, warmup=5, trace=trace)
    if not (
        result["mode"] == "paced"
        and result["initial_device"] == result["device"] == "cuda"
        and result["precision"] == "fp32"
        and result["captured"] == SECONDS * FPS == result["processed"] + result["dropped"]
        and result["processed"] == result["inferred"]
        and result["skipped"] == result["pending"] == result["rendered"] == 0
    ):
        raise RuntimeError(f"Incomplete paced detector trial {index}")
    targets = json.loads((root / "targets.json").read_text())
    with trace.open() as stream:
        complete, timely = timeline([json.loads(line) for line in stream], targets["labels"], FPS)
    save(score / "truth.jsonl", targets["truth"])
    save(score / "complete.jsonl", complete)
    save(score / "timely.jsonl", timely)
    metrics = json.loads(
        subprocess.check_output(
            [str(evaluator), str(Path(__file__).with_name("evaluate.py")), str(score)]
            + (["--counts"] if variant or order[1] == "fasterrcnn_native" else []),
            text=True,
        )
    )
    write(
        folder / "result.json", dict(model=name, metrics=metrics, result=result, trace=sha(trace))
    )


def screening_gate(rows, *, require_identity=False):
    comparisons = []
    for a, b in ((rows[0], rows[1]), (rows[3], rows[2])):
        control, candidate = a["result"], b["result"]
        comparisons.append(
            dict(
                complete_gain=b["metrics"]["complete"]["HOTA"] - a["metrics"]["complete"]["HOTA"],
                timely_gain=b["metrics"]["timely"]["HOTA"] - a["metrics"]["timely"]["HOTA"],
                extra_drops=candidate["dropped"] - control["dropped"],
                candidate_age99=candidate["end_to_end_ms"]["p99"],
                extra_age99=candidate["end_to_end_ms"]["p99"] - control["end_to_end_ms"]["p99"],
            )
        )
        if require_identity:
            control_identity = a["metrics"]["complete"]
            candidate_identity = b["metrics"]["complete"]
            if min(control_identity["CLR_TP"], candidate_identity["CLR_TP"]) <= 0:
                raise ValueError("Identity comparisons require matched observations")
            comparisons[-1].update(
                control_switch_rate=1000 * control_identity["IDSW"] / control_identity["CLR_TP"],
                candidate_switch_rate=1000
                * candidate_identity["IDSW"]
                / candidate_identity["CLR_TP"],
            )
    advance = all(
        pair["complete_gain"] >= 0.02
        and pair["timely_gain"] >= 0.02
        and pair["extra_drops"] <= 0.005 * SECONDS * FPS
        and pair["candidate_age99"] <= 1000 / FPS
        and pair["extra_age99"] <= 3
        and (not require_identity or pair["candidate_switch_rate"] <= pair["control_switch_rate"])
        for pair in comparisons
    )
    return dict(pairs=comparisons, advance=advance)


def native_selection(root):
    from detector_resolution import GATE, SOURCE_PACKAGE, checked_protocol

    import perceptloop

    if Path(perceptloop.__file__).resolve().parent != SOURCE_PACKAGE:
        raise ValueError("Use the checkout source. Set PYTHONPATH to the project's src directory.")
    protocol = checked_protocol(root)
    if (
        protocol["study"] != "native"
        or protocol["gate"] != GATE
        or protocol["arms"].get("fasterrcnn800") != ["fasterrcnn_native", 800]
        or protocol["checkpoints"].get("fasterrcnn_native") != list(NATIVE_FASTER_RCNN_CHECKPOINT)
    ):
        raise ValueError("Native development protocol does not match the paced candidate")
    summary = root / "summary.json"
    record = json.loads(summary.read_text())["fasterrcnn800"]
    if record.get("advance") is not True or record.get("checks") != dict(
        hota_gain=True, hota_interval=True, detector_p95=True, identity=True
    ):
        raise ValueError("The native detector did not clear the development gate")
    return dict(protocol=sha(root / "protocol.json"), summary=sha(summary))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--eval-python", type=Path, required=True)
    parser.add_argument("--trial", type=int, choices=range(len(ORDER)), help=argparse.SUPPRESS)
    parser.add_argument("--video", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--tracker-variant", choices=("reset_recovered_motion",))
    parser.add_argument("--development-selection", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--native-study", type=Path, help="Verified native detector offline run")
    args = parser.parse_args()
    if args.native_study and args.tracker_variant:
        parser.error("Choose either the native detector or a tracker variant")
    order = (
        ("ssdlite", "fasterrcnn_native", "fasterrcnn_native", "ssdlite")
        if args.native_study
        else ORDER
    )
    if args.trial is not None:
        trial(
            args.root, args.video, args.eval_python, args.trial, args.tracker_variant, order=order
        )
        return
    reference = None
    native = None
    if args.native_study:
        if not args.reference:
            parser.error("The native detector comparison requires the frozen manifest")
        native = native_selection(args.native_study)
        reference = json.loads(args.reference.read_text())
    if args.tracker_variant:
        if not args.development_selection or not args.reference:
            parser.error(
                "The tracker comparison requires the verified development gate and frozen manifest"
            )
        selection = json.loads(args.development_selection.read_text())
        if selection["variant"] != args.tracker_variant or not selection["advance"]:
            parser.error("The chosen tracker did not clear the development gate")
        reference = json.loads(args.reference.read_text())
    cache = Path(os.getenv("PERCEPTLOOP_CACHE", ".cache")) / "checkpoints"
    known_checkpoints = CHECKPOINTS | {"fasterrcnn_native": NATIVE_FASTER_RCNN_CHECKPOINT}
    checkpoints = {name: known_checkpoints[name] for name in dict.fromkeys(order)}
    for name, (file, digest) in checkpoints.items():
        if sha(cache / file) != digest:
            raise ValueError(f"Unexpected checkpoint for {name}")
    seqs = sequences(args.data)
    inputs = {s.name: s.digest for s in seqs}
    if reference and (inputs != reference["inputs"] or list(inputs) != list(reference["inputs"])):
        raise ValueError("Frozen sequences or order changed")
    args.root.mkdir(parents=True)
    rows = []
    with TemporaryDirectory(dir=args.root) as tmp:
        video = Path(tmp) / "paced.avi"
        truth, labels = replay(video, seqs, FPS, SECONDS)
        digest = sha(video)
        if reference and digest != reference["video"]:
            raise ValueError("Frozen replay digest changed")
        write(args.root / "targets.json", dict(truth=truth, labels=labels))
        write(
            args.root / "manifest.json",
            dict(
                environment=doctor(),
                order=order,
                fps=FPS,
                seconds=SECONDS,
                video=digest,
                inputs=inputs,
                checkpoints=checkpoints,
                tracker_variant=args.tracker_variant,
                native_selection=native,
                reference_sha256=sha(args.reference) if reference else None,
                development_selection=sha(args.development_selection)
                if args.tracker_variant
                else None,
                source={
                    str(f): sha(f)
                    for f in (
                        Path(__file__),
                        Path("scripts/detector_pilot.py"),
                        Path("scripts/realtime.py"),
                        Path("src/perceptloop/pipeline.py"),
                        Path("src/perceptloop/inference.py"),
                        Path("src/perceptloop/tracking.py"),
                    )
                },
                command=sys.argv,
            ),
        )
        for i, name in enumerate(order):
            print(f"Starting trial {i} {name}", flush=True)
            subprocess.run(
                [sys.executable, __file__, *sys.argv[1:], "--trial", str(i), "--video", str(video)],
                check=True,
            )
            rows.append(json.loads((args.root / str(i) / "result.json").read_text()))
    result = screening_gate(rows, require_identity=bool(args.tracker_variant or args.native_study))
    write(args.root / "summary.json", dict(trials=rows, gate=result))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
