"""Join the two gallery experiments after checking the calibration and test inputs."""

import argparse
import json
from pathlib import Path


def build(root: Path) -> Path:
    def read(folder, name):
        return json.loads((folder / f"{name}.json").read_text())

    extended = root / "extended"
    first, second = (read(folder, "manifest") for folder in (root, extended))
    if (
        first.get("extended")
        or not second.get("extended")
        or any(first[k] != second[k] for k in ("calibration", "test", "grid", "inputs"))
        or read(root, "thresholds") != read(extended, "thresholds")
    ):
        raise ValueError("Mismatched parameters or data")
    data = dict(
        short=read(root, "test"),
        extended=read(extended, "test"),
        calibration=read(root, "calibration"),
    )
    for mode in ("color", "hybrid"):
        pairs = [(t["reference"], t["query"]) for t in data["short"][mode]["original"]["trials"]]
        for window in ("short", "extended"):
            for row in data[window][mode].values():
                if pairs != [(t["reference"], t["query"]) for t in row["trials"]]:
                    raise ValueError("Pair order changed")
    output = root / "report.html"
    template = Path(__file__).with_name("gallery.html").read_text(encoding="utf-8")
    output.write_text(
        template.replace("__DATA__", json.dumps(data, allow_nan=False).replace("<", r"\u003c")),
        encoding="utf-8",
    )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    print(build(p.parse_args().root))
