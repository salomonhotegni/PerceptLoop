"""Build a standalone report from one adaptive_study directory."""

import argparse
import json
from html import escape
from pathlib import Path
from statistics import mean


def build(root: Path) -> None:
    scores = json.loads((root / "recognition.json").read_text())
    trials = json.loads((root / "paced.json").read_text())["trials"]
    rows = []
    pairs = []
    for mode, s in scores.items():
        runs = [t["result"] for t in trials if t["mode"] == mode]
        latency = mean(r["end_to_end_ms"]["p95"] for r in runs)
        delay = mean(r["delivery_p95_ms"] for r in runs)
        rows.append(f"""<tr><th>{escape(mode.title())}</th>
        <td>{s["correct"]} / {s["positive_coverage"]}</td><td>{s["false_merges"]} / {s["negative_coverage"]}</td>
        <td>{latency:.2f} ms</td><td>{delay:.1f} ms</td>
        <td>{sum(r["dropped"] for r in runs)} / {sum(r["captured"] for r in runs)}</td></tr>""")
    for group in zip(*(s["trials"] for s in scores.values()), strict=True):
        first = group[0]
        cells = []
        for t in group:
            outcome = "Miss" if t["positive"] else "Separate"
            if t["linked"]:
                outcome = "Return" if t["positive"] else "False link"
            if not t["covered"]:
                outcome = "Uncovered"
            cells.append(f'<td data-result="{outcome}">{outcome}</td>')
        pairs.append(f"""<tr data-pair="{"positive" if first["positive"] else "negative"}">
        <th>{escape(first["reference"])}</th><td>{escape(first["query"])}</td>{"".join(cells)}</tr>""")
    a = scores["adaptive"]
    e = a["events"]
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>PerceptLoop · Adaptive memory</title>
    <style>
    body{{font:16px/1.55 system-ui;color:#172e3b;background:#f4f6f5;margin:5% auto;padding:0 4%;max-width:980px}}
    h1{{font-size:clamp(30px,5vw,54px);line-height:1.08;letter-spacing:-.04em;margin:.4em 0}}
    header{{border-top:5px solid #096b65;padding-top:18px;color:#096b65;font-weight:bold;letter-spacing:.1em}}
    section{{overflow:auto;background:white;border:1px solid #d5dfde;border-radius:12px}}
    table{{border-collapse:collapse;width:100%;text-align:left;white-space:nowrap;font-variant-numeric:tabular-nums}}
    th,td{{padding:12px;border-bottom:1px solid #e6ebeb}}thead{{background:#163743;color:white}}
    [data-result="False link"]{{background:#ffe5de;color:#9c2c14;font-weight:bold}}
    [data-result="Return"]{{background:#d7f4e9;color:#155447}}
    [data-result="Uncovered"]{{color:#64717a}}
    select{{font:inherit;padding:5px;margin:0 0 14px 8px}}p{{max-width:78ch}}
    </style>
    <header>PERCEPTLOOP &nbsp; / &nbsp; 13</header><h1>Adaptive object memory</h1>
    <p>Each matcher saw identical detections in 16 return trials and 14 different-object trials after a simulated hour. The first two columns count covered pairs only.</p>
    <section><table><thead><tr><th>Matcher</th><th>Returns</th><th>False links</th><th>Frame p95</th><th>Delivery p95</th><th>Dropped</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></section>
    <p>Timing uses separate 30 fps asynchronous replays. Each p95 is the mean of two ten-second runs. Frame time ends at output. Delivery covers the wait for a detector result.</p>
    <p>Adaptive memory accepted {e.get("deep_verified", 0)} of {e.get("deep_checked", 0)} deep checks. Reference databases held {a["prototypes"]} anchors using {a["extra_bytes"]:,} bytes of vector data.</p>
    <h2>Restart trials</h2>
    <label>Show<select onchange="document.querySelectorAll('[data-pair]').forEach(r=>r.hidden=!!this.value &amp;&amp; r.dataset.pair!==this.value)">
    <option value="">All pairs</option><option value="positive">Same object</option><option value="negative">Different objects</option></select></label>
    <section><table><thead><tr><th>Reference</th><th>Query</th>{"".join("<th>" + escape(k.title()) + "</th>" for k in scores)}</tr></thead>
    <tbody>{"".join(pairs)}</tbody></table></section>
    <p>Uncovered means at least one window lacked a linked track overlapping the annotated object by 0.5 IoU or more.</p></html>"""
    (root / "report.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
