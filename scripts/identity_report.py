"""Build the standalone paired identity evidence report."""

import argparse
import json
from pathlib import Path

import numpy as np


def collect(root):
    data = {}
    for split in ("panel", "holdout"):
        a, b = [
            json.loads((root / f"{split}-{mode}.json").read_text())
            for mode in ("baseline", "robust")
        ]
        for x, y in zip(a["trials"], b["trials"], strict=True):
            if (x["reference"], x["query"]) != (y["reference"], y["query"]):
                raise ValueError("Mismatched trial order")
        data[split] = [a, b]
    rows = json.loads((root / "cost.json").read_text())["rows"]
    data["cost"] = [
        [
            n,
            *[
                round(
                    float(
                        np.median([r["ms"] for r in rows if r["size"] == n and r["robust"] == mode])
                    ),
                    2,
                )
                for mode in (False, True)
            ],
        ]
        for n in sorted({r["size"] for r in rows})
    ]
    return data


def build(root):
    payload = json.dumps(collect(root), allow_nan=False).replace("<", r"\u003c")
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PerceptLoop · Identity recovery</title>
<style>
body{font:16px/1.55 system-ui;color:#172e3b;background:#f4f6f5;margin:4% auto;padding:0 4%;max-width:1150px}
h1{font-size:clamp(30px,5vw,54px);line-height:1.08;letter-spacing:-.04em;margin:.4em 0}
header{border-top:5px solid #096b65;padding-top:18px;color:#096b65;font-weight:bold;letter-spacing:.1em}
section{overflow:auto;background:white;border:1px solid #d5dfde;border-radius:12px}
table{border-collapse:collapse;width:100%;text-align:left;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:10px 12px;border-bottom:1px solid #e6ebeb}thead{background:#163743;color:white}
[data-value="False link"]{background:#ffe5de;color:#9c2c14;font-weight:bold}
[data-value="Recovered"]{background:#d7f4e9;color:#155447;font-weight:bold}
[data-value="Uncovered"]{color:#64717a}
select{font:inherit;padding:5px;margin:0 0 14px 8px}p{max-width:85ch}
</style>
<header>PERCEPTLOOP &nbsp; / &nbsp; 18</header><h1>Which identities returned?</h1>
<label>Evaluation set<select id="split"><option value="panel">54 restart pairs</option><option value="holdout">Nine separate clips</option></select></label>
<p id="intro"></p>
<section><table><thead><tr><th>Mode</th><th>Covered</th><th>Correct returns</th><th>False links</th><th>Extra views</th><th>Vector bytes</th></tr></thead><tbody id="summary"></tbody></table></section>
<p>Returns and false links use only covered pairs. The separate clips have no different-object controls. The restart clock advances by a simulated hour.</p>
<h2>Decision evidence</h2>
<label>Show<select id="filter"><option value="miss">Baseline misses</option><option value="changed">Changed links</option><option value="all">All pairs</option><option value="negative">Different objects</option></select></label>
<span id="count" aria-live="polite"></span>
<section><table><thead><tr><th>Reference</th><th>Query</th><th>Baseline evidence</th><th>Final view</th><th>Rival</th><th>Best saved</th><th>Second</th><th>Result</th></tr></thead><tbody id="pairs"></tbody></table></section>
<p>Final view and rival show baseline color similarities for the annotated reference and its closest competitor. Best saved and second appear only for a successful history recovery. The diagnostic gives one observed obstacle per missed positive. Several can coexist.</p>
<h2>CPU cost of one unmatched arrival</h2>
<section><table><thead><tr><th>Same-class objects</th><th>Baseline median</th><th>History median</th></tr></thead><tbody id="cost"></tbody></table></section>
<p>Each synthetic object has 16 saved views. Times cover one memory update using in-memory SQLite, excluding detection and tracking. Each median uses twelve measurements.</p>
<script>
const data=PAYLOAD;
const $=id=>document.getElementById(id);
function row(id,values){const tr=$(id).insertRow();for(const v of values){const td=tr.insertCell();td.textContent=v;td.dataset.value=v}}
const ratio=(x,n)=>n?x+' / '+n:'—';
const score=x=>x==null?'—':x.toFixed(3);
function outcome(t){return !t.covered?'Uncovered':t.positive?(t.linked?(t.history?'Recovered':'Return'):'Miss'):(t.linked?'False link':'Separate')}
function render(){
 const split=data[$('split').value],a=split[0],b=split[1];
 $('summary').replaceChildren();$('pairs').replaceChildren();
 $('intro').textContent='The latest-view matcher linked '+a.correct+' correct returns. Adding corroborating views linked '+b.correct+'. Both modes used identical detector outputs and crop coordinates.';
 split.forEach((s,i)=>row('summary',[i?'With history':'Latest view',ratio(s.positive_coverage+s.negative_coverage,s.trials.length),ratio(s.correct,s.positive_coverage),ratio(s.false_merges,s.negative_coverage),s.views,s.views*256]));
 const f=$('filter').value;
 a.trials.forEach((t,i)=>{const u=b.trials[i];
 if(({changed:t.linked!==u.linked,all:true,negative:!t.positive,miss:t.positive&&t.covered&&!t.linked})[f])row('pairs',[t.reference,t.query,t.reason,score(t.similarity),score(t.runner),score(u.history?u.selected:null),score(u.second),outcome(u)])});
 $('count').textContent=' · '+$('pairs').rows.length+' shown'}
$('filter').onchange=render;$('split').onchange=render;render();
for(const [n,a,b] of data.cost)row('cost',[n,a.toFixed(2)+' ms',b.toFixed(2)+' ms']);
</script></html>"""
    (root / "report.html").write_text(html.replace("PAYLOAD", payload), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
