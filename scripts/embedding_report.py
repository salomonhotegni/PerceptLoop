"""Build a self-contained summary without images or descriptor vectors."""

import argparse
import json
from pathlib import Path


def build(root: Path) -> Path:
    def read(name):
        return json.loads((root / f"{name}.json").read_text())

    data = {name: read(name) for name in ("results", "profiles", "coverage", "thresholds")}
    for mode, cases in data["results"].items():
        for case, row in cases.items():
            trials = row["trials"]
            cutoff = data["thresholds"][mode]
            for positive, field in [(True, "correct"), (False, "false_merges")]:
                subset = [t for t in trials if t["positive"] == positive and t["score"] is not None]
                if sum(t["score"] >= cutoff for t in subset) != row[field]:
                    raise ValueError(f"Inconsistent {mode} {case} {field}")
    template = Path(__file__).with_name("embeddings.html").read_text(encoding="utf-8")
    page = template.replace("__DATA__", json.dumps(data, allow_nan=False).replace("<", r"\u003c"))
    output = root / "report.html"
    output.write_text(page, encoding="utf-8")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    print(build(p.parse_args().root))
