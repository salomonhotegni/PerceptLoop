import argparse
import json
import logging
import sqlite3
from contextlib import closing
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import cv2
import yaml

from .ask import PROVIDERS, SYSTEM, ask, choose, message, records
from .core import POLICIES, PROFILES, Settings, settings
from .episodes import Episodes
from .inference import MockDetector, SSDLite, doctor
from .pipeline import run
from .rfdetr import RFDETR
from .rfdetr import SIZE as RFDETR_SIZE
from .scene import KINDS, export, query
from .yolox import MODELS, YOLOX, parse_input


def default_backend(cfg: Settings, args: argparse.Namespace) -> str:
    """YOLOX-S, unless an option works only with SSDLite."""
    if cfg.appearance != "color":
        reason = f"{cfg.appearance} appearance"
    elif args.size is not None or cfg.size != 320:
        reason = "the size setting"
    elif args.cuda_byte_upload:
        reason = "--cuda-byte-upload"
    else:
        return "yolox-s"
    logging.info("Using the SSDLite detector, which %s needs", reason)
    return "ssdlite"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="perceptloop")
    parser.add_argument(
        "--version", action="version", version=f"PerceptLoop {version('perceptloop')}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    scene = commands.add_parser(
        "scene", help="Query retained object observations and spatial relationships"
    )
    scene.add_argument("--db", type=Path, required=True)
    scene.add_argument("--label")
    scene.add_argument("--id", type=int)
    scene.add_argument("--kind", choices=KINDS)
    scene.add_argument("--session")
    scene.add_argument(
        "--at",
        type=float,
        help="Last matching update at or before this source second, requires --session",
    )
    scene.add_argument("--limit", type=int, default=1, help="Maximum number of matching updates")
    scene.add_argument("--question", help="Where was my backpack last seen?")
    scene.add_argument("--html", type=Path, help="Write a standalone local snapshot to a new file")
    recall = commands.add_parser("recall")
    recall.add_argument("--db", type=Path, required=True)
    recall.add_argument("--label")
    recall.add_argument("--id", type=int)
    recall.add_argument("--history", action="store_true")
    recall.add_argument("--limit", type=int, default=20)
    forget = commands.add_parser("forget")
    forget.add_argument("--db", type=Path, required=True)
    forget.add_argument("--id", type=int, required=True)
    asking = commands.add_parser(
        "ask", help="Answer a free-form question about a memory database with a language model"
    )
    asking.add_argument("question", nargs="+", help="for example: where did the cup go?")
    asking.add_argument("--db", type=Path, required=True)
    asking.add_argument("--session", help="use only records from this session ID")
    asking.add_argument(
        "--provider",
        choices=PROVIDERS,
        help="bedrock (default), anthropic or openai for any OpenAI-compatible API; "
        "or set PERCEPTLOOP_ASK_PROVIDER",
    )
    asking.add_argument(
        "--model",
        help="model or inference profile ID (defaults: bedrock global.amazon.ergo-1.0, "
        "anthropic claude-opus-5-6)",
    )
    asking.add_argument("--region", help="AWS Region for bedrock (default: your AWS config)")
    asking.add_argument("--aws-profile", help="named AWS profile for bedrock")
    asking.add_argument(
        "--base-url", help="OpenAI-compatible endpoint (default https://api.openai.com/v1)"
    )
    asking.add_argument(
        "--max-tokens",
        type=int,
        help="answer limit including reasoning (default 16000, openai: server default)",
    )
    asking.add_argument(
        "--max-events",
        type=int,
        default=1000,
        help="most recent notable events to send (default 1000)",
    )
    asking.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would be sent and exit without contacting a provider",
    )
    asking.add_argument("--json", action="store_true", help="print a JSON result")
    for command in ("run", "benchmark"):
        p = commands.add_parser(command)
        p.add_argument("--source", required=True, help="webcam or local file")
        p.add_argument("--camera", type=int, default=0)
        p.add_argument("--profile", choices=PROFILES, default="local_4gb")
        p.add_argument("--config", type=Path)
        p.add_argument("--device", choices=("cpu", "cuda", "auto"))
        p.add_argument("--precision", choices=("fp32", "fp16"))
        p.add_argument(
            "--backend",
            choices=("ssdlite", *(f"yolox-{m}" for m in MODELS), "rfdetr-m", "mock"),
            help="detector (default yolox-s, or ssdlite when another option needs it); "
            "larger YOLOX models are slower and more accurate; rfdetr-m finds the most objects "
            "and needs an NVIDIA GPU for real time",
        )
        p.add_argument(
            "--input",
            metavar="WIDTHxHEIGHT",
            help="YOLOX network input in multiples of 32 (default: the frame scaled to 640)",
        )
        for key in ("size", "width", "height", "buffer"):
            p.add_argument("--" + key, type=int)
        p.add_argument("--confidence", type=float)
        p.add_argument(
            "--keep-confidence",
            type=float,
            help="let detections down to this lower score continue confirmed tracks (enables tracking)",
        )
        p.add_argument(
            "--tracking",
            action="store_true",
            default=None,
            help="enable tracking for full inference (automatic for sparse policies and --db)",
        )
        p.add_argument("--value-model", help="Trained JSON predictor for --policy learned")
        p.add_argument("--policy", choices=POLICIES)
        p.add_argument(
            "--flow",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Use sparse optical flow for motion-compensated tracking",
        )
        p.add_argument(
            "--async-inference",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Track while a single detector call runs on live or paced video",
        )
        p.add_argument(
            "--event-driven",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Collect asynchronous measurements between frames on the processing thread",
        )
        p.add_argument(
            "--deadline-aware",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Predict delivery and recheck optional crops against the async resource deadline",
        )
        p.add_argument(
            "--deadline-ms",
            type=int,
            help="Maximum age of an asynchronous measurement (default 250)",
        )
        p.add_argument(
            "--budget-hz", type=float, help="target maximum detector calls per source second"
        )
        p.add_argument(
            "--compute-ms", type=int, help="target detector milliseconds per source second"
        )
        p.add_argument("--min-free-mib", type=int)
        p.add_argument(
            "--uncertainty", type=float, help="position sigma divided by shorter box side"
        )
        p.add_argument(
            "--crop-model", help="Rank selective crop positions using a local JSON model"
        )
        p.add_argument(
            "--selective-recovery",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Budget extra crops using memory, track confidence and local motion",
        )
        p.add_argument(
            "--recovery",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Supplement full detections with one square center crop",
        )
        p.add_argument("--roi", action=argparse.BooleanOptionalAction, default=None)
        p.add_argument(
            "--match-calibration", help="Color confidence counts JSON for return proposals"
        )
        p.add_argument(
            "--min-match-confidence",
            type=float,
            help="Abstain below this confidence (default 0.80)",
        )
        p.add_argument("--appearance", choices=("color", "hybrid", "adaptive"))
        p.add_argument(
            "--embedding-budget", type=int, help="Adaptive pools per detection frame (0-8)"
        )
        p.add_argument(
            "--ablate", choices=("none", "memory", "motion", "uncertainty", "local", "pressure")
        )
        p.add_argument("--db", type=Path, help="opt in to SQLite memory for one scene")
        p.add_argument(
            "--gallery-size",
            type=int,
            help="Appearance prototypes per object (0 disables, maximum 8)",
        )
        p.add_argument(
            "--gallery-threshold", type=float, help="Long-gap gallery score cutoff (0.8 to 1)"
        )
        p.add_argument(
            "--defer-identity",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Retry uncertain long-gap identities before allocating a new object",
        )
        p.add_argument(
            "--fast-retrieval",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Cache and batch robust long-gap history searches on CPU",
        )
        p.add_argument(
            "--robust-memory",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Retain corroborating high-confidence views for long returns",
        )
        p.add_argument(
            "--long-reid-hours",
            type=int,
            help="Opt in to stricter object matching beyond the short window",
        )
        p.add_argument("--interval", type=int)
        p.add_argument("--refresh-ms", type=int)
        p.add_argument("--motion-threshold", type=float)
        p.add_argument("--trace", type=Path, help="new JSONL file for frame decisions and tracks")
        p.add_argument("--warmup", type=int, default=0, help="number of unmeasured detector calls")
        p.add_argument(
            "--warmup-preview", action="store_true", help="warm up on a local video's first frame"
        )
        p.add_argument(
            "--cuda-byte-upload",
            action="store_true",
            help="transfer RGB bytes before CUDA FP32 conversion",
        )
        p.add_argument(
            "--limit", type=int, default=0, help="maximum processed frames (0 unlimited)"
        )
        p.add_argument(
            "--fixed-camera",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="The camera does not move: with memory, an object that comes back to the same "
            "place within 30 seconds keeps its ID",
        )
        p.add_argument(
            "--narrate-after",
            type=float,
            metavar="SECONDS",
            help="narrate a change once it has lasted this long (default 2)",
        )
        p.add_argument(
            "--narrate",
            nargs="?",
            const="-",
            metavar="PATH",
            help="describe events in plain language on stderr, or in a new text file",
        )
        if command == "run":
            p.add_argument("--headless", action="store_true")
            p.add_argument(
                "--record",
                type=Path,
                help="new .avi, .mp4 or .webm file for the annotated frames (.avi is fastest)",
            )
        else:
            p.add_argument("--paced", action="store_true")
    args = parser.parse_args()
    if args.command == "doctor":
        print(json.dumps(doctor(), indent=2))
        return 0
    try:
        if args.command == "scene":
            with closing(Episodes(args.db, readonly=True)) as store:
                snapshots = query(
                    store,
                    label=args.label,
                    object_id=args.id,
                    session=args.session,
                    at=args.at,
                    kind=args.kind,
                    limit=args.limit,
                    question=args.question,
                )
            if args.html:
                export(snapshots, args.html)
                print(json.dumps(dict(output=str(args.html), updates=len(snapshots))))
            else:
                print(json.dumps(snapshots, indent=2))
            return 0
        if args.command == "ask":
            choice = choose(
                args.provider,
                args.model,
                max_tokens=args.max_tokens,
                region=args.region,
                aws_profile=args.aws_profile,
                base_url=args.base_url,
            )
            with closing(Episodes(args.db, readonly=True)) as store:
                extract, stats = records(store, session=args.session, max_events=args.max_events)
            question = " ".join(" ".join(args.question).split())
            user = message(question, extract)
            result = dict(
                question=question, provider=choice.provider, model=choice.model, records=stats
            )
            if args.dry_run:
                if args.json:
                    print(
                        json.dumps(result | dict(dry_run=True, system=SYSTEM, user=user), indent=2)
                    )
                else:
                    print(f"--- system ---\n{SYSTEM}\n--- user ---\n{user}")
                logging.info("Dry run: nothing was sent to %s", choice.provider)
                return 0
            reply = ask(choice, SYSTEM, user)
            if args.json:
                result.update(
                    model=reply.model,
                    answer=reply.text,
                    stop_reason=reply.stop_reason,
                    usage=dict(input_tokens=reply.input_tokens, output_tokens=reply.output_tokens),
                )
                print(json.dumps(result, indent=2))
            else:
                print(reply.text)
            logging.info(
                "%s %s: %s input and %s output tokens",
                choice.provider,
                reply.model,
                reply.input_tokens,
                reply.output_tokens,
            )
            if reply.stop_reason in ("max_tokens", "length"):
                logging.warning("The answer reached the token limit and may be cut off")
            return 0
        if args.command in ("recall", "forget"):
            with closing(Episodes(args.db, readonly=args.command == "recall")) as store:
                if args.command == "forget":
                    print(json.dumps({"deleted": store.forget(args.id)}))
                else:
                    print(
                        json.dumps(
                            store.recent(
                                args.limit,
                                label=args.label,
                                object_id=args.id,
                                history=args.history,
                            ),
                            indent=2,
                        )
                    )
            return 0
        if args.limit < 0 or args.camera < 0:
            raise ValueError("limit and camera must be nonnegative")
        cfg = settings(
            args.profile,
            args.config,
            **{
                k: getattr(args, k)
                for k in (
                    "size",
                    "width",
                    "height",
                    "buffer",
                    "confidence",
                    "keep_confidence",
                    "fixed_camera",
                    "narrate_after",
                    "device",
                    "precision",
                    "tracking",
                    "long_reid_hours",
                    "robust_memory",
                    "fast_retrieval",
                    "defer_identity",
                    "gallery_size",
                    "gallery_threshold",
                    "flow",
                    "async_inference",
                    "deadline_ms",
                    "deadline_aware",
                    "event_driven",
                    "policy",
                    "value_model",
                    "interval",
                    "refresh_ms",
                    "motion_threshold",
                    "budget_hz",
                    "compute_ms",
                    "min_free_mib",
                    "uncertainty",
                    "roi",
                    "recovery",
                    "selective_recovery",
                    "crop_model",
                    "appearance",
                    "embedding_budget",
                    "match_calibration",
                    "min_match_confidence",
                    "ablate",
                )
            },
        )
        if args.source != "webcam" and not Path(args.source).is_file():
            raise ValueError(f"Missing video: {args.source}")
        benchmark = args.command == "benchmark"
        args.backend = args.backend or default_backend(cfg, args)
        if args.cuda_byte_upload and args.backend != "ssdlite":
            raise ValueError("Byte upload requires the SSDLite backend")
        yolox = args.backend.startswith("yolox-")
        if args.size is not None and (yolox or args.backend == "rfdetr-m"):
            raise ValueError("--size applies to SSDLite. Use --input WIDTHxHEIGHT with YOLOX")
        if args.input is not None and not yolox:
            raise ValueError("--input requires a YOLOX backend")
        size = parse_input(args.input) if args.input is not None else None
        if args.warmup_preview and (args.source == "webcam" or args.warmup <= 0):
            raise ValueError("Preview warmup requires a local video file and positive warmup count")
        if yolox:
            detector = YOLOX(cfg, args.backend.removeprefix("yolox-"), size)
        elif args.backend == "rfdetr-m":
            detector = RFDETR(cfg)
        elif args.backend == "mock":
            detector = MockDetector()
        else:
            detector = SSDLite(cfg, cuda_byte_upload=args.cuda_byte_upload)
        result = run(
            args.source,
            cfg,
            detector,
            offline=benchmark and not args.paced,
            headless=benchmark or args.headless,
            limit=args.limit,
            camera=args.camera,
            trace=args.trace,
            db=args.db,
            warmup=args.warmup,
            warmup_preview=args.warmup_preview,
            record=getattr(args, "record", None),
            narrate=args.narrate,
        )
        result.update(
            config=asdict(cfg), backend=args.backend, profile=args.profile, limit=args.limit
        )
        if args.cuda_byte_upload:
            result["cuda_byte_upload"] = True
        if yolox:
            result["input"] = args.input or "auto"
        elif args.backend == "rfdetr-m":
            result["input"] = f"{RFDETR_SIZE}x{RFDETR_SIZE}"
        if benchmark:
            result["environment"] = doctor()
        print(json.dumps(result, indent=2))
        return 0
    except KeyboardInterrupt:
        return 130
    except (
        ValueError,
        RuntimeError,
        OSError,
        ImportError,
        cv2.error,
        yaml.YAMLError,
        sqlite3.Error,
    ) as exc:
        logging.error("%s", exc)
        return 1
