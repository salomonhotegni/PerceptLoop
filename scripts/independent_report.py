"""Audit matched identity windows. Keep real detections separate from box controls."""

import argparse
import json
from collections import Counter
from pathlib import Path

from study import sha
from sustained_report import percentile

MODES = ("immediate", "deferred")
LANES = ("detector", "boxes", "weak")


def key(row):
    return row["reference"], row["query"], row["start"], row["frames"]


def expected(meta, lane):
    names = meta["targets"].copy()
    if lane != "detector":
        names.update(meta["controlled_only"])
    return {
        (f"{a}/{i}", f"{b}/{j}", idx[0], length)
        for a, (label, ids) in names.items()
        for i in ids
        for b, (other, uids) in names.items()
        if label == other
        for j in uids
        for idx in meta["windows"][b][1:]
        for length in meta["lengths"]
    }


def measure(rows):
    positive = [r for r in rows if r["positive"]]
    negative = [r for r in rows if not r["positive"]]
    delays = [r["delay_ms"] for r in rows if r["delay_ms"] is not None]
    return dict(
        total=len(rows),
        positive=len(positive),
        negative=len(negative),
        supported=sum(r["supported"] for r in rows),
        unsupported=dict(Counter(r["reason"] for r in rows if not r["supported"])),
        pos=sum(r["supported"] for r in positive),
        neg=sum(r["supported"] for r in negative),
        correct=sum(r["same"] for r in positive),
        false=sum(r["same"] for r in negative),
        ever_false=sum(r["ever_same"] for r in negative),
        visible=sum(r["visible"] for r in rows),
        linked=sum(r["linked"] for r in rows),
        assigned=len(delays),
        median=percentile(delays, 50),
        p95=percentile(delays),
        waits=sum(r["waits"] for r in rows),
    )


def compare(before, after):
    changes = []
    paired = []
    for a, b in zip(before, after, strict=True):
        if key(a) != key(b) or any(
            a[k] != b[k] for k in ("positive", "label", "visible", "measured")
        ):
            raise ValueError("Unmatched input or detector coverage")
        if a["supported"] and b["supported"]:
            paired.append(b["delay_ms"] - a["delay_ms"])
        if any(a[k] != b[k] for k in ("supported", "same", "ever_same")):
            changes.append(
                dict(
                    pair=key(a),
                    positive=a["positive"],
                    before=a["reason"],
                    after=b["reason"],
                    new_false=not a["positive"]
                    and ((not a["same"] and b["same"]) or (not a["ever_same"] and b["ever_same"])),
                    lost=a["supported"] and not b["supported"],
                )
            )
    return dict(
        immediate=measure(before),
        deferred=measure(after),
        shared=len(paired),
        median_delta=percentile(paired, 50),
        changes=changes,
    )


def validate(rows, grid):
    if len(rows) != len(grid) or set(map(key, rows)) != grid:
        raise ValueError("Missing or repeated pair")
    for r in rows:
        if (
            r["positive"] != (r["reference"] == r["query"])
            or not 0 <= r["linked"] <= r["measured"] <= r["visible"] <= r["frames"]
            or (r["delay_ms"] is None) != (r["linked"] == 0)
            or r["supported"] != (r["reason"] in ("linked", "separate"))
            or r["same"] != (r["reason"] == "linked")
            or r["same"]
            and not r["ever_same"]
        ):
            raise ValueError("Inconsistent pair outcomes")


def decision(cells):
    reasons = []
    if not any(
        c["deferred"]["correct"] > c["immediate"]["correct"]
        for c in cells
        if c["lane"] == "detector"
    ):
        reasons.append("No additional correct detector returns")
    if any(c["deferred"]["correct"] < c["immediate"]["correct"] for c in cells):
        reasons.append("Fewer correct returns in at least one condition")
    if any(r["lost"] for c in cells for r in c["changes"]):
        reasons.append("Lost pair coverage")
    if any(r["new_false"] for c in cells for r in c["changes"]):
        reasons.append("New false links")
    if any(c["deferred"]["linked"] < c["immediate"]["linked"] for c in cells):
        reasons.append("Reduced linked frame coverage")
    return dict(
        recommendation="Keep immediate assignment"
        if reasons
        else "Candidate passes the comparison",
        reasons=reasons,
    )


def report(root):
    meta = json.loads((root / "manifest.json").read_text())
    a, b = meta["policies"]
    if a["defer_identity"] or b != a | dict(defer_identity=True):
        raise ValueError("Policy drift")
    if sha(Path(__file__).with_name("independent.py")) != meta["script"] or any(
        sha(Path(path)) != digest for path, digest in meta["files"].items()
    ):
        raise ValueError("Frozen experiment code or calibration changed")
    cells = []
    hashes = {"manifest.json": sha(root / "manifest.json")}
    for lane in LANES:
        grid = expected(meta, lane)
        pair = []
        for mode in MODES:
            path = root / f"{lane}-{mode}.json"
            rows = json.loads(path.read_text())
            validate(rows, grid)
            pair.append(sorted(rows, key=key))
            hashes[path.name] = sha(path)
        for length in meta["lengths"]:
            cells.append(
                dict(
                    lane=lane,
                    frames=length,
                    **compare(*[[r for r in rows if r["frames"] == length] for rows in pair]),
                )
            )
    return dict(cells=cells, hashes=hashes, **decision(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    folder = parser.parse_args().root
    data = report(folder)
    encoded = json.dumps(data, indent=2, allow_nan=False)
    (folder / "summary.json").write_text(encoded, encoding="utf-8")
    data["pairs"] = {
        lane: {mode: json.loads((folder / f"{lane}-{mode}.json").read_text()) for mode in MODES}
        for lane in LANES
    }
    encoded = json.dumps(data, allow_nan=False)
    page = Path(__file__).with_name("independent.html").read_text(encoding="utf-8")
    (folder / "report.html").write_text(
        page.replace("@DATA", encoded.replace("<", r"\u003c")), encoding="utf-8"
    )
    print(data["recommendation"], data["reasons"])
