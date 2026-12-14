"""Standalone placement comparison and per-pair coverage explorer."""

import argparse
import json
from pathlib import Path

from crop_study import MODES, compare
from study import sha


def read(root, name):
    return json.loads((root / f"{name}.json").read_text())


def collect(root):
    training = read(root, "training")
    if sha(root / "crop.json") != training["model"]:
        raise ValueError("Changed crop model")
    data = {"paced": read(root, "paced")["trials"], "training": training["summary"]}
    for split in ("holdout", "panel"):
        data[split] = []
        for mode in MODES:
            row = read(root, f"{split}-{mode}")
            windows = row.pop("windows")
            pairs = [(t["reference"], t["query"]) for t in row["trials"]]
            if mode == "heuristic":
                schedule = windows
                expected = pairs
            if pairs != expected:
                raise ValueError("Changed trial order")
            compare(schedule, windows, mode)
            if sum(bool(r["box"]) for w in windows for r in w) != row["extra"]:
                raise ValueError("Changed crop count")
            data[split].append(row)
    return data


def build(root):
    data = collect(root)
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PerceptLoop · Crop placement</title>
<style>
body{font:16px/1.55 system-ui;color:#172e3b;background:#f4f6f5;margin:4% auto;padding:0 4%;max-width:1120px}
h1{font-size:clamp(30px,5vw,54px);line-height:1.08;letter-spacing:-.04em;margin:.4em 0}
header{border-top:5px solid #096b65;padding-top:18px;color:#096b65;font-weight:bold;letter-spacing:.1em}
section{overflow:auto;background:white;border:1px solid #d5dfde;border-radius:12px}
table{border-collapse:collapse;width:100%;text-align:left;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:10px 12px;border-bottom:1px solid #e6ebeb}thead{background:#163743;color:white}
[data-value="False link"]{background:#ffe5de;color:#9c2c14;font-weight:bold}
[data-value="Return"]{background:#d7f4e9;color:#155447}
[data-value="Uncovered"]{color:#64717a}
select{font:inherit;padding:5px;margin:0 0 14px 8px}p{max-width:85ch}
#summary tr:last-child{border-top:3px solid #9bb9b4;background:#eff8f6}
details{margin-top:24px}summary{font-size:1.2em;font-weight:600;cursor:pointer}
</style>
<header>PERCEPTLOOP &nbsp; / &nbsp; 17</header><h1>Where should the extra pass go?</h1>
<label>Evaluation set<select id="split"><option value="holdout">Nine separate clips</option><option value="panel">54 restart pairs</option></select></label>
<p id="intro"></p>
<section><table><thead><tr><th>Mode</th><th>Crops</th><th>Detections</th><th>Tracked</th><th>Covered</th><th>Returns</th><th>False links</th><th>Detector cost</th></tr></thead><tbody id="summary"></tbody></table></section>
<p>The first four rows use equal pass counts per window. Center and learned placement replay the heuristic's timing. Periodic uses evenly spaced center crops. The final row lets learned choices affect future scheduling.</p>
<p>Detections and tracked measurements count visible target frames with at least 0.5 IoU. Returns and false links are fractions of covered positive and negative pairs. Cost is mean estimated detector time per request, excluding planning.</p>
<h2>Restart outcomes</h2>
<label>Show<select id="filter"><option value="changed">Differences only</option><option value="all">All pairs</option><option value="positive">Same object</option><option value="negative">Different objects</option></select></label>
<span id="count" aria-live="polite"></span>
<section><table><thead><tr><th>Reference</th><th>Query</th><th>Heuristic</th><th>Center</th><th>Periodic</th><th>Learned</th><th>Closed loop</th></tr></thead><tbody id="pairs"></tbody></table></section>
<p>A miss means the object was covered on both sides but the return did not link. Uncovered pairs lacked a qualifying linked track on one or both sides.</p>
<h2>Paced playback</h2>
<section><table><thead><tr><th>Mode</th><th>Inferred frames</th><th>Crops</th><th>Moved</th><th>Frame p95</th><th>Delivery p95</th><th>Stale</th><th>Dropped</th></tr></thead><tbody id="runs"></tbody></table></section>
<p>Each row covers ten seconds at 30 source fps. Delivery time includes waiting for the asynchronous detector. These timing runs allow each planner to set its own schedule.</p>
<details><summary>Training evidence by clip</summary>
<p>Informative frames are detector misses where at least two crop locations produced different rewards.</p>
<section><table><thead><tr><th>Clip</th><th>Missed target</th><th>Informative frames</th></tr></thead><tbody id="training"></tbody></table></section></details>
<script>
const data=PAYLOAD;
const $=id=>document.getElementById(id);
function row(id,values){const tr=$(id).insertRow();for(const v of values){const td=tr.insertCell();td.textContent=v;td.dataset.value=v}}
const modes=['Heuristic','Center','Periodic','Learned','Closed loop'];
const ms=x=>x==null?'—':x.toFixed(1)+' ms';
const ratio=(x,n)=>n?x+' / '+n:'—';
const coverage=s=>s.positive_coverage+s.negative_coverage;
function outcome(t){return !t.covered?'Uncovered':t.positive?(t.linked?'Return':'Miss'):(t.linked?'False link':'Separate')}
function render(){
 const split=data[$('split').value],a=split[0],b=split[3];
 $('summary').replaceChildren();$('pairs').replaceChildren();
 $('intro').textContent='Across '+a.requests+' requests, the learned ranker moved '+b.moved+' of '+b.extra+' crops. Coverage went from '+coverage(a)+' to '+coverage(b)+' of '+a.trials.length+' trials. Correct returns went from '+a.correct+' to '+b.correct+'.';
 split.forEach((s,i)=>row('summary',[modes[i],s.extra,ratio(s.detected,s.visible),ratio(s.tracked,s.visible),ratio(coverage(s),s.trials.length),ratio(s.correct,s.positive_coverage),ratio(s.false_merges,s.negative_coverage),ms(s.mean_ms)]));
 const f=$('filter').value;
 a.trials.forEach((t,i)=>{const values=split.map(s=>outcome(s.trials[i]));
 if(({changed:new Set(values).size>1,all:true,negative:!t.positive,positive:t.positive})[f])row('pairs',[t.reference,t.query,...values])});
 $('count').textContent=' · '+$('pairs').rows.length+' shown'}
$('filter').onchange=render;$('split').onchange=render;render();
for(const {mode,result:r} of data.paced)row('runs',[mode==='rollout'?'Closed loop':'Heuristic',r.inferred,r.recovery_calls,r.rerouted_crops,ms(r.end_to_end_ms.p95),ms(r.delivery_p95_ms),r.stale,r.dropped])
for(const [name,r] of Object.entries(data.training))row('training',[name,r.missed,r.informative])
</script></html>"""
    (root / "report.html").write_text(
        html.replace("PAYLOAD", json.dumps(data, allow_nan=False).replace("<", r"\u003c")),
        encoding="utf-8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
