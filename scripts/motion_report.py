"""Join the paired tracking replay and the separate paced comparison."""

import argparse
import json
from pathlib import Path

from study import sha


def build(root: Path) -> Path:
    def read(name):
        return json.loads((root / name).read_text())

    inputs = read("manifest.json")["inputs"]
    paced = read("paced/summary.json")
    for rate, trials in paced.items():
        for key, r in trials.items():
            path = root / "paced" / "trials" / rate / f"{key}.jsonl"
            if sha(path) != r["trace_sha256"]:
                raise ValueError("Invalid trace")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            delivered = [x["completion"]["frame"] for x in rows if x["completion"]]
            if r["drained"]:
                delivered.append(r["drained"]["frame"])
            if delivered != [x["frame"] for x in rows if x["detect"]]:
                raise ValueError("Missing or out-of-order result")
    data = dict(
        summary=read("summary.json"),
        metrics=read("metrics.json"),
        paced=paced,
        frames=sum(v["frames"] for v in inputs.values()),
        calls=sum(v["calls"] for v in inputs.values()),
    )
    output = root / "report.html"
    template = Path(__file__).with_name("motion.html").read_text(encoding="utf-8")
    output.write_text(
        template.replace("__DATA__", json.dumps(data, allow_nan=False).replace("<", r"\u003c")),
        encoding="utf-8",
    )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    print(build(p.parse_args().root))
