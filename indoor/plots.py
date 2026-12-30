"""A standalone two-floor replay, and validation curves suitable for Markdown."""

import csv
import json

import jax
import numpy as np

from .data import BRIDGES, SHAFTS
from .env import A, P, T
from .report import SEED


def training(path, source):
    if not source.exists():
        return
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    steps = int(rows[-1]["steps"])
    selected = np.argmax([float(row["score"]) for row in rows])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 328" fill="#e5f2fd" font-size="13" font-family="sans-serif">',
        '<rect width="1040" height="328" fill="#111f32"/>',
        '<text x="25" y="36" font-size="22" font-weight="600">F3 + F4   /   Periodic survey</text>',
        f'<text x="1015" y="36" text-anchor="end" fill="#aabfd4">Validation  ·  {steps:,} team steps  ·  selected update {rows[selected]["update"]}</text>',
    ]
    for i, (name, title, color) in enumerate(
        [
            ("collected", "Fingerprint collection", "#54e2be"),
            ("violation", "Missed inspections", "#ffb35e"),
            ("repeat", "Covered in both periods", "#8fb6ff"),
        ]
    ):
        x0 = 24 + 338 * i
        values = np.array([float(row[name]) for row in rows])
        x = np.array([float(row["steps"]) * 300 / steps + x0 for row in rows])
        low = np.floor(values.min() * 10.0) / 10
        high = max(low + 0.1, np.ceil(values.max() * 10.0) / 10)
        y = 270 - 142 * (values - low) / (high - low)
        svg.append(
            f'<text x="{x0}" y="78" font-size="15">{title}</text><text x="{x0 + 300}" y="78" text-anchor="end" fill="{color}" font-size="16">{values[selected]:.2%}</text>'
        )
        for t in (0, 0.5, 1.0):
            yy = 270 - 142 * t
            svg.append(
                f'<path d="M{x0} {yy}h300" stroke="#3a4d63"/><text x="{x0}" y="{yy - 6}" fill="#aabfd4">{low + (high - low) * t:.0%}</text>'
            )
        line = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y))
        svg.append(
            f'<polyline points="{line}" stroke="{color}" stroke-width="2.5" fill="none"/><circle r="4" cx="{x[selected]}" cy="{y[selected]}" fill="white"/>'
        )
        svg.append(
            f'<text x="{x0}" y="300">0</text><text x="{x0 + 300}" y="300" text-anchor="end">{steps / 1e6:g}M steps</text>'
        )
    path.write_text("".join(svg) + "</svg>")


def draw(path, w, traces, source):
    training(path / "training.svg", source)
    # Recorded noise keys use the same split as deploy() at trial index zero.
    key = jax.random.split(jax.random.fold_in(jax.random.key(SEED), 0))[0]
    first = w.reset(key).initial
    samples = {}
    for name, (locations, actions, ids, take) in traces.items():
        rows = [[]]
        for idx, v in zip(ids, take, strict=True):
            rows.append([[int(i), int(idx[i, k]), int(v[i, k])] for i, k in np.argwhere(v > 0)])
        samples[name] = {
            "at": [[w.start] * A] + locations.tolist(),
            "actions": actions.tolist(),
            "take": rows,
        }
    payload = {
        "nodes": w.nodes.tolist(),
        "poi": w.poi.tolist(),
        "demand": [first.tolist(), w.init.tolist()],
        "bridges": BRIDGES,
        "lifts": SHAFTS.tolist(),
        "runs": samples,
        "T": T,
        "P": P,
    }
    (path / "replay.html").write_text(
        PAGE.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    )


PAGE = """<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Site 2 · Periodic fingerprint survey</title>
<style>
*{box-sizing:border-box}
body{background:#091421;color:#cad7e8;font:15px system-ui;max-width:1370px;margin:18px auto;padding:0 20px}
header,section,nav,.row,.line{display:flex;align-items:center;gap:18px}
header,.row,.line{justify-content:space-between}
h1{font-size:24px;color:white;margin:4px 0}
small{color:#98adc6}
nav{padding:13px 0;flex-wrap:wrap}
article{flex:1;overflow:hidden;background:#102136;border:1px solid #263c57;border-radius:11px}
canvas{width:100%;display:block}
.row,.line{padding:10px 14px}
.row b{font-size:19px;color:white}
.line{font:14px system-ui;flex-wrap:wrap;gap:5px}
select,button{color:white;background:#18314d;border:1px solid #374f6a;border-radius:6px;padding:8px;cursor:pointer}
button{background:#62dfbc;color:#07291f;font-weight:bold;width:65px}
input{accent-color:#62dfbc;flex:1}output{width:170px;text-align:center;font-variant-numeric:tabular-nums}
@media(max-width:800px){section,header{flex-direction:column;align-items:start}article{width:100%}}
</style>
<header><div><small>SITE 02   /   MADRL-PosVCS   /   NOISY TRIAL 01</small><h1>Periodic fingerprint survey</h1></div>
<div><span style="color:#5ae2c2">●</span> Pending &nbsp; <span style="color:#6584a0">●</span> Sampled &nbsp; <span style="color:#ffbc74">▣</span> Elevator &nbsp; <span style="color:#c797fb">┄</span> Bridge</div></header>
<nav><select id="policy" aria-label="Policy"></select><button id="play">Play</button>
<input id="tick" type="range" min="0" max="250" value="93" aria-label="Step">
<output id="readout"></output><label><input id="trace" type="checkbox" checked> Trails</label></nav>
<section></section>
<div class="line" id="total"></div>
<small>Five vehicles start together on F3. Both floors receive a fresh batch after step 125. Dots are scaled by remaining fingerprint volume. The trails show the latest 48 moves. Select a policy to rerun the same episode offline.</small>
<script>
const d=__DATA__, $=s=>document.querySelector(s),color=['#ffae76','#c79dff','#ffee71','#7caff9','#ff91c5'];
let x0=Math.min(...d.nodes.map(n=>n[2]))-28,y0=Math.min(...d.nodes.map(n=>n[1]))-28;
let W=Math.max(...d.nodes.map(n=>n[2]))+28-x0,H=Math.max(...d.nodes.map(n=>n[1]))+28-y0;
let panels=[0,1].map(f=>{
 let node=document.createElement('article');$('section').append(node);
 node.innerHTML='<div class="row"><b>F'+(f+3)+'</b><span></span></div><canvas></canvas><div class="line"></div>';
 let c=node.querySelector('canvas');c.width=2*W;c.height=2*H;
 let g=c.getContext('2d');g.scale(2,2);return {node,g};
});
let opt=$('#policy');opt.innerHTML=Object.keys(d.runs).map(k=>'<option>'+k+'</option>').join('');opt.value='trained';
const xy=([y,x])=>[x-x0,y-y0],pt=id=>xy(d.nodes[id].slice(1)),sum=a=>a.reduce((s,v)=>s+v,0),pct=(v,n)=>(100*v/n).toFixed(1)+'%';
function draw(){
 let t=+$('#tick').value,period=+(t>d.P),run=d.runs[opt.value],start=period*d.P;
 let init=d.demand[period],left=init.slice(),here=run.at[t],allCollected=0,rides=0;
 for(let i=1;i<=t;i++){
  for(let [a,k,v] of run.take[i]){allCollected+=v;if(i>start)left[k]-=v}
  rides+=run.actions[i-1].filter(a=>a==25||a==26).length
 }
 $('#readout').innerText='Period '+(period+1)+'   ·   '+t+' / '+d.T;
 $('#total').innerHTML='<b>Both periods &nbsp; '+pct(allCollected,sum(d.demand.flat()))+'</b><span>'+allCollected.toLocaleString()+' fingerprints &nbsp; · &nbsp; '+rides+' elevator rides</span>';
 panels.forEach(({node,g},f)=>{
 function dot(x,y,r,c){g.fillStyle=c;g.beginPath();g.arc(x,y,r,0,2*Math.PI);g.fill()}
 function line(a,b,c,width){g.beginPath();g.moveTo(...a);g.lineTo(...b);g.strokeStyle=c;g.lineWidth=width;g.stroke()}
 g.fillStyle='#0b1929';g.fillRect(0,0,W,H);
 let seen=0,count=0,got=0,total=0;
 for(let [z,y,x] of d.nodes)if(z==f)dot(x-x0,y-y0,1.7,'#3c506a');
 g.setLineDash([3,3]);for(let [a,b] of d.bridges)line(xy(a),xy(b),'#b388f5',1.6);g.setLineDash([]);
 for(let p of d.lifts[f]){let [x,y]=xy(p);g.strokeStyle='#ffbc74';g.lineWidth=2;g.strokeRect(x-7,y-7,14,14)}
 d.poi.forEach(([z,y,x],k)=>{
  if(z!=f)return;count++;seen+=+(left[k]<init[k]);total+=init[k];got+=init[k]-left[k];
  dot(x-x0,y-y0,3.3,'#6584a0');
  if(left[k])dot(x-x0,y-y0,2.8+left[k]/80,'#5ae2c2')
 });
 if($('#trace').checked)for(let i=Math.max(1,t-47);i<=t;i++){
  run.at[i].forEach((dest,a)=>{
   let src=run.at[i-1][a];if(d.nodes[dest][0]==f&&d.nodes[src][0]==f)line(pt(src),pt(dest),color[a]+'bd',2)
  })
 }
 for(let [a,k] of run.take[t])if(d.poi[k][0]==f)line(pt(run.at[t-1][a]),xy(d.poi[k].slice(1)),'white',2);
 let agents=0;here.forEach((id,a)=>{
  if(d.nodes[id][0]!=f)return;agents++;let [x,y]=pt(id);
  dot(x,y,10,'#071320');dot(x,y,8,color[a]);g.fillStyle='#091727';g.font='bold 12px system-ui';g.fillText(a+1,x-3.5,y+4);
 });
 node.querySelector('.row span').innerText=agents+' vehicles';
 node.querySelector('.line').innerHTML='<span>Sites visited &nbsp; '+seen+' / '+count+'</span><span>Collected &nbsp; '+pct(got,total)+'</span>';
 });
}
let timer;$('#play').onclick=()=>{
 if(timer){clearInterval(timer);timer=null;$('#play').innerText='Play'}
 else{$('#play').innerText='Pause';timer=setInterval(()=>{$('#tick').value=(+$('#tick').value+1)%(d.T+1);draw()},150)}
};
for(let el of document.querySelectorAll('select,input'))el.oninput=draw;draw();
</script>"""
