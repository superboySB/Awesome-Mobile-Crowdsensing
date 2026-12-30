"""Offline paired trajectory replay and compact, dependency-free SVG report."""

import csv
import json

import numpy as np

from mcs.pairmap import paired_map

# configs/config.py at the pinned GCRL source revision, including the two commented sites.
GEOMETRY = {
    "ncsu": (
        [[-78.6988, 35.7651], [-78.6628, 35.7896]],
        [3255.4913305859623, 2718.3945272795013],
    ),
    "kaist": (
        [[127.3475, 36.3597], [127.3709, 36.3793]],
        [2100.207579392558, 2174.930950809533],
    ),
    "purdue": ([[-86.93, 40.4203], [-86.9103, 40.4313]], [1667, 1222]),
}


def paired_html(city, data):
    bounds, metres = GEOMETRY[city.lower()]
    page = (
        HTML.replace("__CAMPUS__", city)
        .replace("__HEIGHT__", str(round(1000 * metres[1] / metres[0])))
        .replace("__DATA__", json.dumps(data, separators=(",", ":")))
    )
    return paired_map(page, city, bounds, metres)


def render(w, tapes, summary, history, out):
    xy = np.concatenate([tapes["gcrl"][0].people, tapes["gcrl"][1].people[-1:]])
    data = {
        "people": xy.astype(int).tolist(),
        "extent": w.site.extent,
        "radius": w.radius,
        "policies": {},
    }
    for name, (prev, nxt, info) in tapes.items():
        pos = np.concatenate([prev.pos, nxt.pos[-1:]])
        age = np.concatenate([prev.age, nxt.age[-1:]])
        data["policies"][name] = {
            "pos": pos.tolist(),
            "age": age.astype(int).tolist(),
            "energy": (
                1 - np.concatenate([prev.energy, nxt.energy[-1:]]).mean(-1) / 359640
            )
            .round(5)
            .tolist(),
        }
    page = paired_html(w.site.folder, data)
    (out / "replay.html").write_text(page)
    with history.open() as f:
        curve = list(csv.DictReader(f))
    (out / "results.svg").write_text(svg(w.site.folder, summary, curve))


def svg(campus, summary, curve):
    vals = summary["test"]
    y = np.array([float(v["aoi"]) for v in curve])
    steps = np.array([int(v["cycle"]) for v in curve])
    lo, hi = y.min(), y.max()
    pts = " ".join(
        f"{540 + 315 * x / steps.max():.1f},{320 - 196 * (a - lo) / max(hi - lo, 0.01):.1f}"
        for x, a in zip(steps, y)
    )
    bar = max(v["aoi"] for v in vals.values())
    items = []
    for i, (name, v) in enumerate(vals.items()):
        color = "#0d8367" if name == "gcrl" else "#6284af"
        width = 230 * v["aoi"] / bar
        top = 96 + 32 * i
        items.append(
            f'<text x="30" y="{top + 15}">{name}</text><rect x="135" y="{top}" width="{width}" height="18" fill="{color}"/><text x="{144 + width}" y="{top + 15}">{v["aoi"]:.2f}</text>'
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="900" height="420" viewBox="0 0 900 420">
<rect width="900" height="420" fill="#f9fbfd"/>
<g fill="#213552" font-family="sans-serif" font-size="15">
<text x="30" y="38" font-weight="bold" font-size="23">{campus} · AoI (15 s steps) ↓</text>
<text x="30" y="76">Held-out time block · {summary["pairs"]} paired starts</text>
<text x="530" y="76">Validation · best cycle {summary["cycle"]}</text>
{"".join(items)}
<path d="M540,110 V321 H855" fill="none" stroke="#69809d"/>
<text x="476" y="128">{hi:.3f}</text><text x="476" y="321">{lo:.3f}</text>
<polyline points="{pts}" stroke="#0d8367" stroke-width="3" fill="none"/>
<text x="535" y="346">0</text><text x="650" y="346">Cycle</text><text x="835" y="346">{steps.max()}</text>
<text x="30" y="403">Full 120-step replay · center start · greedy {summary["full"]["greedy"]["aoi"]:.3f} · GCRL {summary["full"]["gcrl"]["aoi"]:.3f}</text>
</g></svg>
"""


HTML = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__CAMPUS__ · GCRL</title>
<style>
body{background:#101e32;color:#e3eefb;margin:3vw auto;max-width:1180px;padding:0 20px;font:16px system-ui}
main{display:grid;grid-template-columns:1fr 1fr;gap:22px}
h1{font-size:24px} canvas{width:100%;border-radius:12px}
h3{font-size:18px}section{min-width:0}div{display:flex;gap:16px;align-items:center}
p{line-height:1.65;color:#aec9dc}input{flex:1;min-width:30px;accent-color:#56e6ba}
button{color:#121f30;background:#69e8c3;padding:9px 16px;border:none;border-radius:8px}
@media(max-width:720px){main{grid-template-columns:1fr}}
</style>
<h1>__CAMPUS__ · 双策略回放</h1>
<p>同起点、同轨迹。椭圆为无人机采集范围，白线是最近的航迹。行人由浅蓝变红表示信息逐渐过期，绿色表示本步已采集。</p>
<div><button id="play">播放</button><input id="slider" type="range" min="0" value="1" aria-label="时间步"><b id="clock"></b></div>
<main id="charts"></main>
<script>
const D=__DATA__, names={greedy:'单步贪心',gcrl:'GCRL'}, $=id=>document.getElementById(id), s=$('slider');
s.max=D.people.length-1;
for(const k in names)$('charts').insertAdjacentHTML('beforeend','<section><h3>'+names[k]+'</h3><canvas width="1000" height="__HEIGHT__" id="'+k+'"></canvas><p id="'+k+'info"></p></section>');
function draw(){
 const t=+s.value; $('clock').textContent=t*15+' s / '+s.max*15+' s';
 for(const [k,r] of Object.entries(D.policies)){
  const c=$(k).getContext('2d'),[W,H]=D.extent,sx=c.canvas.width/W,sy=c.canvas.height/H;
  const pt=([x,y])=>[x*sx,c.canvas.height-y*sy];
  c.clearRect(0,0,c.canvas.width,c.canvas.height);
  c.fillStyle='#061a356e';c.fillRect(0,0,c.canvas.width,c.canvas.height);
  r.pos[t].forEach((p,i)=>{
   c.beginPath();r.pos.slice(Math.max(0,t-14),t+1).forEach(q=>c.lineTo(...pt(q[i])));
   c.strokeStyle='#e0efffa0';c.lineWidth=3;c.stroke();
   c.beginPath();c.ellipse(...pt(p),sx*D.radius,sy*D.radius,0,0,7);c.strokeStyle='#65ddec';c.stroke();
   c.fillStyle='#53dee618';c.fill();c.beginPath();c.arc(...pt(p),11,0,7);c.fillStyle='#ffdf92';c.fill();
  });
  D.people[t].forEach((p,i)=>{
   const a=r.age[t][i];c.beginPath();c.arc(...pt(p),8,0,7);
   c.fillStyle=t&&a===1?'#37e6ad':a<5?'#a1c7ff':a<10?'#ffab66':'#ff6573';c.fill();
  });
  const age=r.age[t],avg=age.reduce((a,b)=>a+b)/age.length;
  $(k+'info').textContent='当前平均 AoI '+avg.toFixed(2)+' 步 · 本步采集 '+(t?age.filter(x=>x===1).length:0)+' 人 · 平均耗电 '+(r.energy[t]*100).toFixed(1)+'%';
 }
}
let timer=0;
function stop(){clearInterval(timer);timer=0;$('play').textContent='播放'}
$('play').onclick=()=>{if(timer)return stop();if(s.value===s.max)s.value=0;
 $('play').textContent='暂停';timer=setInterval(()=>{s.value=+s.value+1;draw();if(s.value===s.max)stop()},230)};
s.oninput=draw;draw()
</script></html>"""
