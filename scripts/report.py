"""Render a self-contained research report with aggregate data only."""

import argparse
import hashlib
import json
from pathlib import Path


def action_changes(root: Path, rows: dict, policies: dict) -> dict:
    """Audit the trace digests before counting differences from timer actions."""
    counts = dict.fromkeys(policies, 0)
    for name, trials in rows.items():
        actions = {}
        for key in policies:
            path = root / "val" / name / f"{key}.jsonl"
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != trials[key]["trace_sha256"]:
                    raise ValueError("Trace changed")
            with path.open() as trace:
                actions[key] = [json.loads(line)["detect"] for line in trace]
            if (
                len(actions[key]) != trials[key]["frames"]
                or sum(actions[key]) != trials[key]["calls"]
            ):
                raise ValueError("Incomplete action trace")
        for key in policies:
            counts[key] += sum(a != b for a, b in zip(actions[key], actions["timer"], strict=True))
    return counts


def results(root: Path) -> dict:
    def read(name: str) -> dict:
        return json.loads((root / f"{name}.json").read_text())

    summary = read("summary")
    manifest = read("manifest")
    device = (
        manifest["device"] if "device" in manifest else manifest["candidates"]["grid-0"]["device"]
    )
    summary["device"] = manifest["environment"].get("gpu", "CPU") if device == "cuda" else "CPU"
    trials = read("val")
    if "ablations" in summary:
        summary["changed"] = action_changes(root, trials, summary["ablations"])
    summary["sequences"] = {
        name: {
            k: {m: row[m] for m in summary["val"][k] if m != "pareto"}
            for k, row in rows.items()
            if k in summary["val"]
        }
        for name, rows in trials.items()
    }
    if (root / "retrieval.json").exists():
        summary["retrieval"] = read("retrieval")
    if (root / "paced.json").exists():
        summary["paced"] = read("paced")["summary"]
    return summary


def build(root: Path) -> Path:
    if (root / "summary.json").exists():
        summary = results(root)
    else:
        spec = json.loads((root / "manifest.json").read_text())["spec"]
        summary = {"budgets": [results(root / f"{hz}hz") for hz in spec["budgets"]]}
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    page = template.replace(
        "__RESULTS__", json.dumps(summary, allow_nan=False).replace("<", r"\u003c")
    )
    output = root / "report.html"
    output.write_text(page, encoding="utf-8")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    print(build(p.parse_args().study))
