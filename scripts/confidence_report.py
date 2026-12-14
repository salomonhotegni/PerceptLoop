"""Offline confidence diagnostics and paired restart decisions."""

import argparse
import json
from pathlib import Path


def build(root):
    data = {
        name: json.loads((root / f"{name}.json").read_text())
        for name in ("restart", "reliability", "restart_manifest")
    }
    data["cutoff"] = data.pop("restart_manifest")["cutoff"]
    payload = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PerceptLoop · Confidence calibration</title>
<style>
body{font:16px/1.55 system-ui;color:#172e3b;background:#f4f6f5;margin:4% auto;padding:0 4%;max-width:980px}
h1{font-size:clamp(30px,5vw,54px);line-height:1.08;letter-spacing:-.04em;margin:.4em 0}
header{border-top:5px solid #096b65;padding-top:18px;color:#096b65;font-weight:bold;letter-spacing:.1em}
section{overflow:auto;background:white;border:1px solid #d5dfde;border-radius:12px}
table{border-collapse:collapse;width:100%;text-align:left;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:10px 14px;border-bottom:1px solid #e6ebeb}thead{background:#163743;color:white}
[data-value="False link"]{background:#ffe5de;color:#9c2c14;font-weight:bold}
[data-value="Return"]{background:#d7f4e9;color:#155447}
[data-value="Uncovered"]{color:#64717a}
select{font:inherit;padding:5px;margin:0 0 14px 8px}p{max-width:80ch}
</style>
<header>PERCEPTLOOP &nbsp; / &nbsp; 14</header><h1>When to abstain</h1>
<p id="intro"></p>
<section><table><thead><tr><th>Matcher</th><th>Correct returns</th><th>False links</th><th>Uncovered</th></tr></thead><tbody id="summary"></tbody></table></section>
<p>Restart trials use an artificial one-hour delay. Each fraction uses only pairs with a qualifying track in both windows. A miss can arise at any stage of matching.</p>
<h2>How reliable are the scores?</h2>
<p id="metrics"></p>
<section><table><thead><tr><th>Color similarity</th><th>Estimate</th><th>Observed</th><th>Same / total</th></tr></thead><tbody id="bins"></tbody></table></section>
<p>Each ordered pair of clips votes once in every band it reaches using detector boxes aligned with annotations. Votes are correlated. These estimates depend on the mix of pairs and can differ from live match precision.</p>
<h2>Restart decisions</h2>
<label>Show<select id="filter"><option value="changed">Changed by calibration</option><option value="all">All pairs</option><option value="original">Milestone 13</option><option value="extra">Added pairs</option><option value="negative">Different objects</option></select></label>
<span id="count" aria-live="polite"></span>
<section><table><thead><tr><th>Reference</th><th>Query</th><th>Color</th><th>Adaptive</th><th>Calibrated</th></tr></thead><tbody id="pairs"></tbody></table></section>
<script>
const {restart,reliability:r,cutoff}=PAYLOAD;
const $=id=>document.getElementById(id);
function row(id,values){const tr=$(id).insertRow();for(const v of values){const td=tr.insertCell();td.textContent=v;td.dataset.value=v}}
const modes=['color','adaptive','calibrated'];
const base=restart.adaptive,cal=restart.calibrated;
$('intro').textContent='At a confidence cutoff of '+cutoff.toFixed(2)+', adaptive matching went from '+base.false_merges+' to '+cal.false_merges+' false links and from '+base.correct+' to '+cal.correct+' correct returns across '+base.trials.length+' trials.';
for(const mode of modes){
const s=restart[mode];row('summary',[mode,s.correct+' / '+s.positive_coverage,s.false_merges+' / '+s.negative_coverage,s.trials.length-s.positive_coverage-s.negative_coverage])}
const pct=x=>x==null?'—':(100*x).toFixed(1)+'%';
const fmt=x=>x==null?'—':x.toFixed(3);
$('metrics').textContent='On '+r.votes+' evaluation votes, the Brier score was '+fmt(r.brier)+' for calibrated confidence and '+fmt(r.raw_brier)+' for raw similarity treated as probability. Lower is better. Expected calibration error was '+pct(r.ece)+'.';
r.bins.forEach((b,i)=>{let n=b.positive+b.negative;row('bins',['['+b.floor.toFixed(2)+', '+(r.bins[i+1]?r.bins[i+1].floor.toFixed(2)+')':'1.00]'),pct(b.estimate),pct(n?b.positive/n:null),b.positive+' / '+n])});
function outcome(t){return !t.covered?'Uncovered':t.positive?(t.linked?'Return':'Miss'):(t.linked?'False link':'Separate')}
function render(){
$('pairs').replaceChildren();const f=$('filter').value;
base.trials.forEach((t,i)=>{const results=modes.map(m=>outcome(restart[m].trials[i]));
if(({changed:results[1]!==results[2],all:true,original:t.original,extra:!t.original,negative:!t.positive})[f])row('pairs',[t.reference,t.query,...results])});
$('count').textContent=' · '+$('pairs').rows.length+' shown'}
$('filter').onchange=render;render()
</script></html>"""
    (root / "report.html").write_text(html.replace("PAYLOAD", payload), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
