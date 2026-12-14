"""Build a self-contained summary of the retrieval parity and cost runs."""

import argparse
import json
from pathlib import Path

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>PerceptLoop · Memory retrieval</title>
<style>
body{margin:5vh auto;padding:0 4%;max-width:980px;background:#f4f6f7;color:#15304a;
font:16px/1.5 system-ui}h1{font-size:clamp(28px,5vw,46px);margin:8px 0;letter-spacing:-.04em}
header,strong{color:#00665c}header{font-weight:bold;letter-spacing:.1em}
section{overflow:auto;background:white;border:1px solid #d5e0e5;border-radius:12px;padding:20px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:right;border-bottom:1px solid #dee7eb;padding:11px 8px}
th:first-child,td:first-child{text-align:left}
select{font:inherit;padding:5px;margin:0 10px 12px 0} label{display:inline-block}
small,p{color:#465f72}h2{margin-bottom:8px}td:last-child{font-weight:bold;color:#00665c}
</style>
<header>PERCEPTLOOP &nbsp; / &nbsp; 19</header>
<h1>Visual memory retrieval</h1>
<strong>PARITY</strong> &nbsp; @parity
<p>Matched replay compares all trial fields, scores and event totals. The holdout has no negative controls.</p>
<h2>CPU time per arrival</h2>
<p>Each object has 16 stored views. Cold loads the history during the update. Warm starts with all
views cached. Lower times are better.</p>
<label>Scene <select id="scene"><option value="miss">No match</option>
<option value="return">One return</option><option value="crowded">Competing matches</option></select></label>
<label>Statistic <select id="stat"><option value="0">Median</option><option value="1">p95</option></select></label>
<section><table><thead><tr><th>Objects</th><th>Scalar ms</th><th>Cold ms</th><th>Warm ms</th>
<th>Arrays KiB</th><th>Scalar / warm</th></tr></thead><tbody></tbody></table>
<p id="reads" aria-live="polite"></p></section>
<p>12 timed updates per cell with rotating order and one discarded round. The p95 is descriptive
with this small sample. In-memory SQLite copies exclude disk, setup, detector and camera time.
Array sizes exclude Python, SQLite and temporary allocations.</p>
<script>
const data=@rows, scene=document.querySelector('#scene'), stat=document.querySelector('#stat');
function draw(){
 const body=document.querySelector('tbody');body.replaceChildren();
 for(const r of data.filter(r=>r.case===scene.value)){
  const [a,b,c]=['scalar','cold','warm'].map(k=>r.summary[k][stat.value]);
  const tr=body.insertRow(), record=k=>r.records.find(x=>x.mode===k);
  for(const x of [r.size,a.toFixed(2),b.toFixed(2),c.toFixed(2),
    (record('warm').arrays/1024).toFixed(1),(a/c).toFixed(2)+'×'])tr.insertCell().textContent=x;
  document.querySelector('#reads').textContent='At '+r.size+' objects the scalar, cold and warm paths use '+
    [record('scalar').reads,record('cold').reads,record('warm').reads].join(' / ')+' history SELECTs per arrival.';
 }
}
scene.onchange=stat.onchange=draw;draw();
</script></html>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root

    def read(name):
        return json.loads((root / (name + ".json")).read_text(encoding="utf-8"))

    parity = []
    for split in ("panel", "holdout"):
        data = read(split + "-fast")
        if data != read(split + "-scalar"):
            raise ValueError(f"{split} mismatch")
        parity.append(f"{len(data['trials'])} {split} trials")
    rows = json.dumps(read("cost")["rows"], allow_nan=False).replace("<", r"\u003c")
    html = PAGE.replace("@parity", " and ".join(parity) + " identical").replace("@rows", rows)
    (root / "report.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
