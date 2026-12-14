"""Build the local pair explorer from a complete coverage experiment."""

import argparse
import json
from pathlib import Path


def build(root):
    data = {
        n: json.loads((root / f"{n}.json").read_text())
        for n in ("baseline", "recovery", "timing", "paced")
    }
    if any(
        (a["reference"], a["query"]) != (b["reference"], b["query"])
        for a, b in zip(data["baseline"]["trials"], data["recovery"]["trials"], strict=True)
    ):
        raise ValueError("Mismatched restart panels")
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PerceptLoop · Coverage recovery</title>
<style>
body{font:16px/1.55 system-ui;color:#172e3b;background:#f4f6f5;margin:4% auto;padding:0 4%;max-width:1050px}
h1{font-size:clamp(30px,5vw,54px);line-height:1.08;letter-spacing:-.04em;margin:.4em 0}
header{border-top:5px solid #096b65;padding-top:18px;color:#096b65;font-weight:bold;letter-spacing:.1em}
section{overflow:auto;background:white;border:1px solid #d5dfde;border-radius:12px}
table{border-collapse:collapse;width:100%;text-align:left;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:10px 14px;border-bottom:1px solid #e6ebeb}thead{background:#163743;color:white}
[data-value="False link"],[data-value="Lost"]{background:#ffe5de;color:#9c2c14;font-weight:bold}
[data-value="Return"],[data-value="Recovered"]{background:#d7f4e9;color:#155447}
[data-value="Uncovered"]{color:#64717a}
select{font:inherit;padding:5px;margin:0 0 14px 8px}p{max-width:80ch}
</style>
<header>PERCEPTLOOP &nbsp; / &nbsp; 15</header><h1>Detection and tracking coverage</h1>
<p id="intro"></p>
<section><table><thead><tr><th>Mode</th><th>Covered pairs</th><th>Correct returns</th><th>False links</th><th>Detector median</th></tr></thead><tbody id="summary"></tbody></table></section>
<p>Coverage requires a linked track overlapping the annotated object by at least 0.5 IoU in each window. Correct returns and false links use covered pairs only. Offline detector times include feature extraction.</p>
<h2>Restart trials</h2>
<label>Show<select id="filter"><option value="missing">Baseline gaps</option><option value="changed">Changed coverage</option><option value="positive">Same object</option><option value="negative">Different objects</option><option value="all">All pairs</option></select></label>
<span id="count" aria-live="polite"></span>
<section><table><thead><tr><th>Reference</th><th>Query</th><th>Baseline</th><th>Recovery</th><th>Coverage</th></tr></thead><tbody id="pairs"></tbody></table></section>
<p>For uncovered trials, each entry gives the reference and query stages in order. Absent means there was no annotated target in that window. No class means no detection of the requested class. Poor overlap means a same-class box never reached 0.5 IoU.</p>
<h2>Paced playback</h2>
<section><table><thead><tr><th>Mode</th><th>Inferred frames</th><th>Extra passes</th><th>Frame p95</th><th>Delivery p95</th><th>Stale</th><th>Dropped</th></tr></thead><tbody id="runs"></tbody></table></section>
<p>Each row covers ten seconds at 30 source fps. Frame time ends at headless output. Delivery time includes waiting for the asynchronous detector. These runs measure timing only.</p>
<script>
const {baseline:a,recovery:b,timing, paced}=PAYLOAD;
const $=id=>document.getElementById(id);
function row(id,values){const tr=$(id).insertRow();for(const v of values){const td=tr.insertCell();td.textContent=v;td.dataset.value=v}}
const modes=['Full frame','Full + crop'];
const ms=x=>x==null?'—':x.toFixed(1)+' ms';
const coverage=s=>s.positive_coverage+s.negative_coverage;
$('intro').textContent='Adding a square center crop changed coverage from '+coverage(a)+' to '+coverage(b)+' of '+a.trials.length+' restart trials. Both modes use the same calibration file and tracking rules.';
[a,b].forEach((s,i)=>row('summary',[modes[i],coverage(s)+' / '+s.trials.length,s.correct+' / '+s.positive_coverage,s.false_merges+' / '+s.negative_coverage,ms(timing.median_ms[i])]));
const stage=s=>s.replace('_',' ');
function outcome(t){return !t.covered?stage(t.reference_stage)+' / '+stage(t.query_stage):t.positive?(t.linked?'Return':'Miss'):(t.linked?'False link':'Separate')}
function render(){
$('pairs').replaceChildren();const f=$('filter').value;
a.trials.forEach((t,i)=>{const u=b.trials[i],changed=t.covered!==u.covered;
if(({changed,all:true,missing:!t.covered,negative:!t.positive,positive:t.positive})[f])row('pairs',[t.reference,t.query,outcome(t),outcome(u),changed?(u.covered?'Recovered':'Lost'):u.covered?'Covered':'Uncovered'])});
$('count').textContent=' · '+$('pairs').rows.length+' shown'}
$('filter').onchange=render;render()
for(const {recovery,result:r} of paced.trials)row('runs',[modes[+recovery],r.inferred,r.recovery_calls,ms(r.end_to_end_ms.p95),ms(r.delivery_p95_ms),r.stale,r.dropped])
</script></html>"""
    (root / "report.html").write_text(
        html.replace("PAYLOAD", json.dumps(data, allow_nan=False).replace("<", r"\u003c")),
        encoding="utf-8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
