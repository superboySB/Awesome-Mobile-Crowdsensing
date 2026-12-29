"""Self-contained comparison of two recorded CrazyMCS-17 trajectories."""

import csv
import json
from html import escape

import numpy as np


def render(out, task, tapes, summary, curve):
    n = (task.amount > 0).sum()
    payload = {
        "xy": task.xy[:n].tolist(),
        "walls": np.argwhere(task.wall).tolist(),
        "stations": task.stations.tolist(),
        "radius": float(task.radius),
        "runs": {},
    }
    for name, s in tapes.items():
        payload["runs"][name] = {
            "pos": s.pos.tolist(),
            "energy": s.energy.round(3).tolist(),
            "used": s.used.sum(1).round(3).tolist(),
            "collected": (1 - s.left.sum(-1) / task.amount.sum()).round(5).tolist(),
            # Encode remaining mass per PoI as a byte fraction of its original mass.
            "fraction": np.rint(s.left[:, :n] / task.amount[None, :n] * 255).astype(int).tolist(),
        }
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).replace("<", "\\u003c")
    (out / "replay.html").write_text(HTML.replace("__TASK__", raw))
    with curve.open() as f:
        trace = list(csv.DictReader(f))
    (out / "results.svg").write_text(plot(summary, trace))


def plot(summary, trace):
    test = summary["heldout"]
    h = max(440, 125 + len(test) * 32)
    peak = max(v["efficiency"] for v in test.values())
    marks = []
    for i, (name, m) in enumerate(test.items()):
        y = 100 + 32 * i
        width = m["efficiency"] * 235 / max(peak, 1e-9)
        fill = "#087a68" if name == "transfer" else "#476b97"
        marks.append(
            f'<text x="26" y="{y + 15}">{escape(name)}</text><rect x="124" y="{y}" width="{width}" height="18" fill="{fill}"/><text x="{135 + width}" y="{y + 15}">{m["efficiency"]:.4f}</text>'
        )
    vals = np.array([float(r["efficiency"]) for r in trace])
    lo, hi = vals.min(), vals.max()
    points = " ".join(
        f"{535 + 319 * int(row['step']) / max(int(trace[-1]['step']), 1):.1f},{330 - 200 * (v - lo) / max(hi - lo, 1e-9):.1f}"
        for row, v in zip(trace, vals)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{h}" viewBox="0 0 900 {h}">
<rect width="100%" height="100%" fill="#f6f9fc"/>
<g font-family="sans-serif" font-size="14" fill="#213553">
<text x="26" y="39" font-size="24" font-weight="700">CrazyMCS · collection efficiency ↑</text>
<text x="26" y="78">Tasks 17–20 · {summary["pairs"]} trials per task</text>
<text x="535" y="78">Validation · tasks 15–16</text>
{"".join(marks)}
<path d="M535 115 V330 H865" fill="none" stroke="#91a6c0"/>
<polyline points="{points}" stroke="#087a68" stroke-width="3" fill="none"/>
<text x="475" y="135">{hi:.4f}</text><text x="475" y="331">{lo:.4f}</text>
<text x="531" y="353">0</text><text x="660" y="353">Updates</text><text x="826" y="353">{trace[-1]["step"]}</text>
<text x="26" y="{h - 15}">Models trained on all 20 tasks have seen the evaluation maps.</text>
</g></svg>
"""


HTML = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CrazyMCS 17 · 采集回放</title>
<style>
body{background:#0d2032;color:#e9f5ff;max-width:1140px;margin:2em auto;padding:0 14px;font:16px system-ui}
main{display:grid;grid-template-columns:1fr 1fr;gap:20px}
h1{font-size:24px}canvas{width:100%;border-radius:10px}section{min-width:0}div{display:flex;gap:15px}
p{color:#b4c9da;line-height:1.55}input{flex:1;min-width:60px;accent-color:#56e6bc}
button{background:#56e6bc;color:#152945;border:0;border-radius:8px;padding:8px 18px}
@media(max-width:750px){main{grid-template-columns:1fr}}
</style>
<h1>任务 17 · 配对采集回放</h1>
<p>红点大小表示各点剩余数据比例。深色矩形是障碍物，绿色方块是充电站，圆圈是当前采集半径。回放展示第一个评测样本。</p>
<div><button id="play">播放</button><input id="slider" type="range" min="0" max="400" value="1" aria-label="步数"><b id="clock"></b></div>
<main id="charts"></main>
<script>
const data=__TASK__, $=id=>document.getElementById(id), s=$('slider');
const runs=Object.entries(data.runs);
runs.forEach(([name],i)=>{
 $('charts').insertAdjacentHTML('beforeend','<section><h3 id="title'+i+'"></h3><canvas width="800" height="800" id="map'+i+'"></canvas><p id="info'+i+'"></p></section>');
 $('title'+i).textContent=name
});
function draw(){
 const t=+s.value;$('clock').textContent=t+' / 400';
 runs.forEach(([name,r],i)=>{
  const c=$('map'+i).getContext('2d');
  const pt=([x,y])=>[x*50,800-y*50];
  c.fillStyle='#24405a';c.fillRect(0,0,800,800);c.strokeStyle='#466580';c.lineWidth=1;
  for(let j=0;j<17;j++){
   c.beginPath();c.moveTo(j*50,0);c.lineTo(j*50,800);
   c.moveTo(0,j*50);c.lineTo(800,j*50);c.stroke()
  }
  c.fillStyle='#0b1523';for(const [x,y] of data.walls)c.fillRect(x*50,750-y*50,50,50);
  c.fillStyle='#52dfb9';for(const p of data.stations){const [x,y]=pt(p);c.fillRect(x-11,y-11,22,22)}
  data.xy.forEach((p,k)=>{const a=r.fraction[t][k]/255;c.fillStyle=a?'#fc8576':'#718da3';
   c.beginPath();c.arc(...pt(p),2+6*a,0,7);c.fill()
  });
  r.pos[t].forEach((p,k)=>{
   c.beginPath();r.pos.slice(Math.max(0,t-50),t+1).forEach(q=>c.lineTo(...pt(q[k])));
   c.strokeStyle=k?'#ffe292':'#63d8ff';c.lineWidth=3;c.stroke();
   c.beginPath();c.arc(...pt(p),50*data.radius,0,7);c.stroke();
   c.fillStyle=c.strokeStyle;c.beginPath();c.arc(...pt(p),10,0,7);c.fill()
  });
  $('info'+i).textContent='已采集 '+(r.collected[t]*100).toFixed(1)+'% · 剩余电量 '+r.energy[t].map(v=>v.toFixed(1)).join(' / ')+' · 总耗电 '+r.used[t].toFixed(1)
 })
}
let timer=0;
function stop(){clearInterval(timer);timer=0;$('play').textContent='播放'}
$('play').onclick=()=>{if(timer)return stop();if(s.value===s.max)s.value=0;
 $('play').textContent='暂停';timer=setInterval(()=>{s.value=+s.value+1;draw();if(s.value===s.max)stop()},90)};
s.oninput=draw;draw()
</script></html>"""
