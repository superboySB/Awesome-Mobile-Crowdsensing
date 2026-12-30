"""Interactive oblique projection of real trajectory records, with KAIST road context."""

import csv
import json
from html import escape

import numpy as np

from mcs import atlas
from mcs.data import load_scene

from .scene import GRID


def render(out, game, tapes, summary, curve):
    base = load_scene("kaist", "static", 1)
    lines = base.nodes[base.edges[base.edges[:, 0] < base.edges[:, 1]]]
    road = (lines / base.extent * GRID).round(3).tolist()
    payload = {
        "roads": road,
        "wall": np.asarray(game.wall).tolist(),
        "poi": (np.asarray(game.points) / base.extent * GRID).round(4).tolist(),
        "runs": {},
    }
    for label, (s, actions) in tapes.items():
        amount = s.offered - s.remaining
        fair = amount.sum(1) ** 2 / np.maximum((amount**2).sum(1) * game.c.points, 1e-9)
        payload["runs"][label] = {
            "pos": s.pos.tolist(),
            "battery": s.battery.round(2).tolist(),
            "fraction": np.rint(255 * s.remaining / s.offered).astype(int).tolist(),
            "collection": (amount.sum(1) / s.offered.sum(1)).round(5).tolist(),
            "fairness": fair.round(5).tolist(),
            "action": actions.tolist(),
        }
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).replace("<", "\\u003c")
    (out / "replay.html").write_text(HTML.replace("__PAYLOAD__", raw))
    with curve.open() as f:
        records = list(csv.DictReader(f))
    (out / "results.svg").write_text(svg(summary, records))


def svg(summary, records):
    test = summary["test"]
    rows = []
    peak = max(v["efficiency"] for s in ("test", "shifted") for v in summary[s].values())
    for i, name in enumerate(test):
        y = 106 + i * 34
        rows.append(f'<text x="25" y="{y + 16}">{escape(name)}</text>')
        for j, (split, color) in enumerate([("test", "#126e8d"), ("shifted", "#df9152")]):
            value = summary[split][name]["efficiency"]
            width = 244 * value / max(peak, 0.001)
            rows.append(
                f'<rect x="145" y="{y + 12 * j}" width="{width}" height="10" fill="{color}"/><text x="{151 + width}" y="{y + 12 * j + 9}" font-size="11">{value:.2f}</text>'
            )
    last = max(1, int(records[-1]["block"]))
    vals = np.array([float(r["efficiency"]) for r in records])
    lo, hi = vals.min(), vals.max()
    pts = " ".join(
        f"{532 + 317 * int(row['block']) / last:.1f},{339 - 204 * (a - lo) / max(hi - lo, 1e-7):.1f}"
        for row, a in zip(records, vals)
    )
    height = 148 + max(290, len(test) * 34)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" viewBox="0 0 900 {height}">
<rect width="100%" height="100%" fill="#f6f8fc"/>
<g font-size="14" font-family="sans-serif" fill="#1b3850">
<text x="25" y="39" font-size="22" font-weight="bold">KAIST · substitute scenario · fairness-weighted Mb/kJ ↑</text>
<text x="25" y="79" fill="#126e8d">Original layout</text><text x="167" y="79" fill="#c66c1a">New building layout</text>
<text x="529" y="79">Validation efficiency</text>
{"".join(rows)}
<path d="M532 118 V340 H859" fill="none" stroke="#89a1b4"/>
<polyline points="{pts}" stroke="#126e8d" stroke-width="3" fill="none"/>
<text x="476" y="140">{hi:.3f}</text><text x="476" y="340">{lo:.3f}</text>
<text x="527" y="367">0</text><text x="653" y="367">Blocks</text><text x="826" y="367">{last}</text>
<text x="25" y="{height - 15}">{summary["pairs"]} paired episodes per layout · Synthetic obstacles and radio conditions</text>
</g></svg>
"""


def map_layer():
    bounds = load_scene("kaist", "static", 1).bounds
    # Draw the full raster in model coordinates and crop to the 12 × 12 plane.
    rect = atlas.image_rect("kaist", bounds, 0, 0, GRID, GRID)
    return f'<img id="tile" hidden src="{atlas.data_uri("kaist")}" data-rect="{json.dumps(list(map(float, rect)))}" alt="">'


HTML = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>KAIST · 灾后感知替代场景</title>
<style>
body{background:#0d2032;color:#e9f5ff;max-width:1180px;margin:2em auto;padding:0 14px;font:16px system-ui}
main{display:grid;grid-template-columns:1fr 1fr;gap:20px}
h1{font-size:24px}canvas{width:100%;border-radius:12px}section{min-width:0}div{display:flex;gap:15px;align-items:center}
p{color:#b4c9da;line-height:1.55}input{flex:1;min-width:40px;accent-color:#56e6bc}
button{background:#56e6bc;color:#152945;border:0;border-radius:8px;padding:8px 18px}
a{color:#b4c9da}@media(max-width:740px){main{grid-template-columns:1fr}div{flex-wrap:wrap}}
</style>
<h1>KAIST · 灾后感知替代场景</h1>
<p>KAIST 校园底图 · 96 个归一化采集点 · 模拟楼体。红点大小代表待收数据比例，彩线是最近的飞行轨迹，垂线指示各机投影。纵向放大便于观察飞行高度。</p>
<div><button id="play">播放</button><input id="time" type="range" min="0" max="80" value="7" aria-label="时隙"><b id="label"></b>
<label for="angle">旋转视角</label><input id="angle" type="range" min="0" max="359" value="36">
<label><input id="base" type="checkbox" checked> 校园地图</label>
<label><input id="roads" type="checkbox"> 路网</label>
<label><input id="walls" type="checkbox" checked> 模拟楼体</label></div>
<p style="font:13px system-ui;margin:9px 0">地图仅供定位 · <a href="https://openfreemap.org/">OpenFreeMap</a> · <a href="https://openmaptiles.org/">© OpenMapTiles</a> · <a href="https://www.openstreetmap.org/copyright">© OpenStreetMap contributors</a></p>
__MAP__
<main id="pair"></main>

<script>
const data=__PAYLOAD__, $=id=>document.getElementById(id), s=$('time'), a=$('angle');
const tile=$('tile'), rect=JSON.parse(tile.dataset.rect);
const runs=Object.entries(data.runs), colors=['#51edbd','#ffc86b','#8ab5ff','#f495da','#ccf197'];
runs.forEach(([name],i)=>{
 $('pair').insertAdjacentHTML('beforeend','<section><h3 id="name'+i+'"></h3><canvas width="920" height="760" id="cv'+i+'"></canvas><p id="stats'+i+'"></p></section>');
 $('name'+i).textContent=name
});
function draw(){
 const t=+s.value, c=Math.cos(a.value*Math.PI/180), u=Math.sin(a.value*Math.PI/180);
 $('label').textContent=t*15+' s';
 function depth([x,y]){return (x-6)*u-(y-6)*c}
 function project([x,y,z=0]){return [460+49*((x-6)*c+(y-6)*u),432+30*depth([x,y])-42*z]}
 function agent([x,y,z]){return [x+.5,y+.5,z+1]}
 runs.forEach(([name,r],i)=>{
  const ctx=$('cv'+i).getContext('2d');
  ctx.fillStyle='#142c41';ctx.fillRect(0,0,920,760);
  function line(points,color,width,fill){
   ctx.beginPath();points.forEach(p=>ctx.lineTo(...project(p)));ctx.strokeStyle=color;ctx.lineWidth=width;
   if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill()}ctx.stroke()
  }
  function dot(p,color,radius){ctx.beginPath();ctx.arc(...project(p),radius,0,7);ctx.fillStyle=color;ctx.fill()}
  line([[0,0],[12,0],[12,12],[0,12]],'#88a2b8',2,'#223f55');
  if($('base').checked&&tile.naturalWidth){
   ctx.save();
   const [ox,oy]=project([0,12]);
   ctx.transform(49*c,30*u,-49*u,30*c,ox,oy);
   ctx.beginPath();ctx.rect(0,0,12,12);ctx.clip();
   ctx.imageSmoothingQuality='high';ctx.drawImage(tile,...rect);
   ctx.restore()
  }
  if($('roads').checked)data.roads.forEach(edge=>line(edge,'#456d94',1.8));
  const [nx,ny]=[82,83];
  ctx.save();ctx.translate(nx,ny);ctx.rotate(Math.atan2(49*u,30*c));
  ctx.beginPath();ctx.moveTo(0,-40);ctx.lineTo(12,2);ctx.lineTo(0,-7);ctx.lineTo(-12,2);
  ctx.fillStyle='#d4e5ef';ctx.fill();ctx.restore();
  ctx.font='bold 20px system-ui';ctx.fillStyle='#fff';ctx.fillText('N',nx-8,ny+27);
  const blocks=[];
  if($('walls').checked)data.wall.forEach((row,x)=>row.forEach((h,y)=>{if(h)blocks.push([x,y,h])}));
  blocks.sort((a,b)=>depth(a)-depth(b)).forEach(([x,y,h])=>{
   const base=[[x,y],[x+1,y],[x+1,y+1],[x,y+1]], roof=base.map(p=>[...p,h]);
   for(let k=0;k<4;k++){const l=(k+1)%4;
    line([base[k],base[l],roof[l],roof[k]],'#6a8399',1,'#3b536bcf')}
   line(roof,'#7895ab',1,'#638096')
  });
  data.poi.forEach(([x,y],n)=>{const frac=r.fraction[t][n]/255;
    dot([x,y],'#fff',3+frac*5);
    dot([x,y],frac?'#d53d32':'#58748a',2+frac*5)
  });
  r.pos[t].forEach((p,n)=>{
   const pos=agent(p), color=colors[n];
   line([[pos[0],pos[1],0],pos],color,1.6);
   const path=r.pos.slice(Math.max(0,t-16),t+1).map(q=>agent(q[n]));
   line(path,'#092d49',7);line(path,color,4);
   const [px,py]=project(pos);
   ctx.save();ctx.translate(px,py);ctx.strokeStyle='#092d49';ctx.fillStyle=color;ctx.lineWidth=3;
   for(const x of [-10,10])for(const y of [-10,10]){
    ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(x,y);ctx.stroke();
    ctx.beginPath();ctx.arc(x,y,6,0,7);ctx.fill();ctx.stroke()
   }
   ctx.fillRect(-6,-6,12,12);ctx.strokeRect(-6,-6,12,12);
   ctx.font='bold 17px system-ui';ctx.lineWidth=5;
   const tag=(p[2]+1)*45+' m';ctx.strokeText(tag,19,-17);ctx.fillText(tag,19,-17);
   ctx.restore()
  });
  $('stats'+i).textContent='采集 '+(r.collection[t]*100).toFixed(1)+'% · 公平指数 '+r.fairness[t].toFixed(3)+' · 当前高度 '+r.pos[t].map(p=>(p[2]+1)*45).join(' / ')+' m'
 })
}
let timer=0;
function stop(){clearInterval(timer);timer=0;$('play').textContent='播放'}
$('play').onclick=()=>{if(timer)return stop();if(s.value===s.max)s.value=0;
 $('play').textContent='暂停';timer=setInterval(()=>{s.value=+s.value+1;draw();if(s.value===s.max)stop()},280)};
for(const id of ['time','angle','base','roads','walls'])$(id).oninput=draw;
tile.onload=draw;draw()
</script></html>""".replace("__MAP__", map_layer())
