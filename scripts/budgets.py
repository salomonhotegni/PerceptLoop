"""Offline scheduler ablations and exact-count controls for the pinned challenge."""

import argparse
import json
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

from compare import FPS, FRAMES, WhiteBoxes, generate, score, truth

from perceptloop.core import Image, Settings, settings
from perceptloop.inference import doctor
from perceptloop.pipeline import run
from perceptloop.scheduling import Decision, Load, Scheduler


class Uniform(Scheduler):
    """Retrospective control given the adaptive run's actual number of calls."""

    def __init__(self, cfg: Settings, count: int, frames: int = FRAMES) -> None:
        super().__init__(cfg)
        if not 1 <= count <= frames:
            raise ValueError("Invalid call count")
        self.indices = {i * frames // count for i in range(count)}

    def decide(
        self,
        index: int,
        t: float,
        image: Image,
        risk: str | None = None,
        *,
        uncertainty: float = 0,
        load: Load | None = None,
    ) -> Decision:
        gap = 1000 * (t - self.last_time)
        detect = index in self.indices
        if detect:
            self.last_time = t
        return Decision(detect, "uniform" if detect else "predict", None, gap, full_gap_ms=gap)


def measure(path: Path, root: Path, name: str, cfg: Settings, control: int | None = None) -> dict:
    trace = root / f"{name}.jsonl"
    r = run(
        str(path),
        cfg,
        WhiteBoxes(),
        offline=True,
        headless=True,
        trace=trace,
        scheduler=Uniform(cfg, control) if control else None,
    )
    if r["processed"] != FRAMES or r["dropped"] or (control and r["inferred"] != control):
        raise RuntimeError(f"Incomplete or unmatched run: {name}")
    return dict(
        config=asdict(cfg),
        control=control,
        calls=r["inferred"],
        roi=r["roi_calls"],
        detector_ms=r["detector_ms"],
        p95_ms=r["end_to_end_ms"]["p95"],
        rss_mib=r["resources"]["peak_sampled_rss_mib"],
        reasons=r["reasons"],
        wall_ms=r["seconds"] * 1000,
        **score(trace),
    )


def sweep(root: Path) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    with (root / "truth.jsonl").open("x") as f:
        for i in range(FRAMES):
            f.write(
                json.dumps(dict(frame=i, tracks=[dict(id=k, box=b) for k, b in truth(i).items()]))
                + "\n"
            )
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "challenge.avi"
        generate(path)
        for policy in ("full", "fixed", "uncertainty", "motion", "memory"):
            results[policy] = measure(
                path, root, policy, settings("cpu", tracking=True, policy=policy)
            )
        for hz in (3, 6, 10):
            for variant in ("none", "motion", "local", "memory", "uncertainty", "pressure", "roi"):
                cfg = settings(
                    "cpu",
                    policy="resource",
                    budget_hz=hz,
                    roi=variant == "roi",
                    ablate="none" if variant == "roi" else variant,
                )
                name = f"{hz}-{variant}"
                results[name] = measure(path, root, name, cfg)
                if variant == "none":
                    key = f"{hz}-uniform"
                    results[key] = measure(path, root, key, cfg, results[name]["calls"])
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--eval-python", type=Path, help="Python executable in TrackEval environment")
    args = p.parse_args()
    results = sweep(args.output)
    if args.eval_python:
        metrics = json.loads(
            subprocess.check_output(
                [
                    str(args.eval_python),
                    str(Path(__file__).with_name("evaluate.py")),
                    str(args.output),
                ],
                text=True,
            )
        )
        for k, r in results.items():
            r.update(metrics[k])
        # Exact quality/call frontier. Do not rank one-off wall time or RSS measurements.
        for r in results.values():
            r["pareto"] = not any(
                q["calls"] <= r["calls"]
                and q["HOTA"] >= r["HOTA"]
                and (q["calls"] < r["calls"] or q["HOTA"] > r["HOTA"])
                for q in results.values()
            )
    (args.output / "summary.json").write_text(
        json.dumps(dict(environment=doctor(), fps=FPS, frames=FRAMES, runs=results), indent=2)
    )
    print("run calls HOTA IDF1 delay_frames")
    for k, r in results.items():
        print(
            k,
            r["calls"],
            round(r.get("HOTA", 0), 4) if "HOTA" in r else "-",
            round(r["IDF1"], 4) if "IDF1" in r else "-",
            r["small_delay_frames"],
        )


if __name__ == "__main__":
    main()
