"""Build an offline frame-budget report and verify all completion references."""

import argparse
import json
from pathlib import Path

from study import sha


def build(root: Path) -> Path:
    results = json.loads((root / "summary.json").read_text())
    for rate, trials in results.items():
        for key, r in trials.items():
            path = root / "trials" / rate / f"{key}.jsonl"
            if sha(path) != r["trace_sha256"]:
                raise ValueError("Trace changed")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            if key == "async":
                done = [x["completion"] for x in rows if x["completion"]]
                if r["drained"]:
                    done.append(r["drained"])
                if [d["frame"] for d in done] != [x["frame"] for x in rows if x["detect"]]:
                    raise ValueError("Missing or out-of-order detector result")
            latency = [None] * r["captured"]
            for x in rows:
                latency[x["frame"]] = round(x["end_to_end_ms"], 3)
            if latency.count(None) != r["dropped"]:
                raise ValueError("Missing frames")
            r["latency"] = latency
    template = Path(__file__).with_name("realtime.html").read_text(encoding="utf-8")
    page = template.replace(
        "__DATA__", json.dumps(results, allow_nan=False).replace("<", r"\u003c")
    )
    out = root / "report.html"
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    print(build(p.parse_args().root))
