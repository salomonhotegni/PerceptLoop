"""Self-contained comparison of crop decisions, matching outcomes and paced timing."""

import argparse
import json
from pathlib import Path


def build(root):
    modes = ["baseline", "recovery", "selective"]
    data = {
        name: json.loads((root / f"{name}.json").read_text())
        for name in modes + ["paced", "choices"]
    }
    trials = [data[k]["trials"] for k in modes]
    for group in zip(*trials, strict=True):
        if len({(t["reference"], t["query"]) for t in group}) != 1:
            raise ValueError("Mismatched panels")
    if [r["mode"] for r in data["paced"]["trials"]] != [
        "off",
        "center",
        "selective",
        "selective",
        "center",
        "off",
    ]:
        raise ValueError("Expected paired three-mode replay")
    picks = data["choices"].pop("choices")
    data["frames"] = len(picks)
    data["crops"] = sum(p["box"] is not None for p in picks)
    enrollment = {}
    offset = 0
    for w in data["selective"]["windows"]:
        end = offset + len(w["frames"])
        rows = picks[offset:end]
        if len(rows) != len(w["frames"]) or any(c["name"] != w["name"] for c in rows):
            raise ValueError("Decision window mismatch")
        if not w["side"]:
            enrollment[w["name"]] = [[c["frame"], c["reason"], c["box"]] for c in rows]
        offset = end
    if offset != len(picks):
        raise ValueError("Extra decisions")
    data["enrollment"] = enrollment
    for k in modes:
        del data[k]["windows"]
    payload = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PerceptLoop · Selective recovery</title>
<style>
body{font:16px/1.55 system-ui;color:#172e3b;background:#f4f6f5;margin:4% auto;padding:0 4%;max-width:1070px}
h1{font-size:clamp(30px,5vw,54px);line-height:1.08;letter-spacing:-.04em;margin:.4em 0}
header{border-top:5px solid #096b65;padding-top:18px;color:#096b65;font-weight:bold;letter-spacing:.1em}
section{overflow:auto;background:white;border:1px solid #d5dfde;border-radius:12px}
table{border-collapse:collapse;width:100%;text-align:left;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:10px 14px;border-bottom:1px solid #e6ebeb}thead{background:#163743;color:white}
[data-value="False link"]{background:#ffe5de;color:#9c2c14;font-weight:bold}
[data-value="Return"]{background:#d7f4e9;color:#155447}
[data-value="Uncovered"]{color:#64717a}
select{font:inherit;padding:5px;margin:0 0 14px 8px}p{max-width:81ch}
#bars{padding:16px}#bars div{display:grid;grid-template-columns:145px 1fr 45px;gap:8px;align-items:center}
#inspect{padding:16px}#strip{display:flex;gap:3px;min-width:560px}button{flex:1;background:#e4e9ec;border:0;border-radius:4px;padding:10px 0;cursor:pointer;color:#163743}button.crop{background:#14766f;color:white}button[aria-pressed=true]{outline:3px solid #d88a26;outline-offset:1px}
i{background:#14766f;display:block;height:14px;border-radius:3px}
</style>
<header>PERCEPTLOOP &nbsp; / &nbsp; 16</header><h1>When does a second pass help?</h1>
<p id="intro"></p>
<section><table><thead><tr><th>Mode</th><th>Covered</th><th>Correct returns</th><th>False links</th><th>Extra passes</th><th>Mean cost</th><th>p95 cost</th></tr></thead><tbody id="summary"></tbody></table></section>
<p>Offline estimates combine cached full-frame timings with crop work. Repeated query windows count once per trial. Correct returns and false links use only pairs with a qualifying track in both windows.</p>
<h2>Selective decisions</h2>
<section id="bars"></section>
<p>Budget and stable decisions skip the crop. Each independent restart window begins with a fresh allowance for two crops.</p>
<section id="inspect"><label>Reference window<select id="clip"></select></label>
<div id="strip"></div><p id="detail" aria-live="polite"></p>
Select a frame to inspect the planner decision. Green marks an extra pass. Coordinates use pixels in the original frame.</section>
<h2>Paced playback</h2>
<section><table><thead><tr><th>Mode</th><th>Inferred frames</th><th>Extra passes</th><th>Frame p95</th><th>Delivery p95</th><th>Stale</th><th>Dropped</th></tr></thead><tbody id="runs"></tbody></table></section>
<p>Each row covers ten seconds at 30 source fps. Frame time ends at headless output. Delivery time includes waiting for the asynchronous detector. These runs measure timing only.</p>
<h2>Restart trials</h2>
<label>Show<select id="filter"><option value="changed">Changed outcomes</option><option value="all">All pairs</option><option value="positive">Same object</option><option value="negative">Different objects</option><option value="missing">Baseline gaps</option></select></label>
<span id="count" aria-live="polite"></span>
<section><table><thead><tr><th>Reference</th><th>Query</th><th>Full frame</th><th>Center</th><th>Selective</th></tr></thead><tbody id="pairs"></tbody></table></section>
<p>Uncovered means at least one window lacked a linked measurement with IoU of 0.5 or greater. A miss means the two windows produced different IDs for the same object.</p>
<script>
const {baseline:a,recovery:b,selective:c,choices:d,frames,crops,paced,enrollment}=PAYLOAD;
const $=id=>document.getElementById(id);
function row(id,values){const tr=$(id).insertRow();for(const v of values){const td=tr.insertCell();td.textContent=v;td.dataset.value=v}}
const modes=['Full frame','Center','Selective'];
const ms=x=>x==null?'—':x.toFixed(1)+' ms';
const coverage=s=>s.positive_coverage+s.negative_coverage;
$('intro').textContent='Selective recovery added '+crops+' crops across '+frames+' replayed requests. It covered '+coverage(c)+' of '+c.trials.length+' trials, compared with '+coverage(b)+' for the center crop and '+coverage(a)+' for full frames alone.';
[a,b,c].forEach((s,i)=>row('summary',[modes[i],coverage(s)+' / '+s.trials.length,s.correct+' / '+s.positive_coverage,s.false_merges+' / '+s.negative_coverage,[0,frames,crops][i],ms(d.mean_ms[i]),ms(d.p95_ms[i])]));
for(const [key,n] of Object.entries(d.reasons).sort((a,b)=>b[1]-a[1])){
let line=document.createElement('div'),bg=document.createElement('span'),bar=document.createElement('i');
bar.style.width=(100*n/frames)+'%';if(['budget','stable'].includes(key))bar.style.background='#8a9ba6';
bg.append(bar);line.append(key.replaceAll('_',' '),bg,String(n));$('bars').append(line)}
for(const name of Object.keys(enrollment))$('clip').add(new Option(name,name));
function inspect(){
 $('strip').replaceChildren();
 for(const [frame,reason,box] of enrollment[$('clip').value]){
 const btn=document.createElement('button');btn.textContent=frame;btn.className=box?'crop':'';
 btn.setAttribute('aria-label','Frame '+frame+', '+reason.replaceAll('_',' '));
 btn.onclick=()=>{for(const other of $('strip').children)other.setAttribute('aria-pressed',String(other===btn));
 $('detail').textContent='Frame '+frame+' · '+reason.replaceAll('_',' ')+(box?' · ('+box.slice(0,2).join(', ')+') to ('+box.slice(2).join(', ')+')':' · Full frame only')};
 $('strip').append(btn)}
 $('strip').firstChild.click()}
$('clip').onchange=inspect;inspect()
function outcome(t){return !t.covered?'Uncovered':t.positive?(t.linked?'Return':'Miss'):(t.linked?'False link':'Separate')}
function render(){
$('pairs').replaceChildren();const f=$('filter').value;
a.trials.forEach((t,i)=>{const values=[t,b.trials[i],c.trials[i]].map(outcome);
if(({changed:new Set(values).size>1,all:true,missing:!t.covered,negative:!t.positive,positive:t.positive})[f])row('pairs',[t.reference,t.query,...values])});
$('count').textContent=' · '+$('pairs').rows.length+' shown'}
$('filter').onchange=render;render()
for(const {mode,result:r} of paced.trials)row('runs',[modes[['off','center','selective'].indexOf(mode)],r.inferred,r.recovery_calls,ms(r.end_to_end_ms.p95),ms(r.delivery_p95_ms),r.stale,r.dropped])
</script></html>"""
    (root / "report.html").write_text(html.replace("PAYLOAD", payload), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
