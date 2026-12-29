"""Offline replay and held-out validation curves, using no web dependencies."""

import csv
import json

import numpy as np


def curves(path, city, source):
    if not source.exists():
        return
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    best = np.argmax([float(row["score"]) for row in rows])
    steps = int(rows[-1]["steps_total"])
    checked = any(float(row.get("rejected", 0)) > 0 for row in rows)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1110 300" font-family="sans-serif" font-size="13" fill="#e6f1f3">',
        '<rect width="1110" height="300" fill="#102232"/>',
        f'<text x="30" y="31" font-size="18" font-weight="600">{city}   /   FD-MAPPO</text>',
        f'<text x="1080" y="30" text-anchor="end" fill="#9fb3c4">Validation  ·  {steps:,} team steps  ·  selected at update {rows[best]["update"]}</text>',
    ]
    for i, (name, title, color) in enumerate(
        [
            ("dcr", "Collected fraction", "#57e5c2"),
            ("fairness", "Jain fairness", "#9eb4ff"),
            ("rejected", "Rejected commands per episode", "#ffb476")
            if checked
            else ("hit", "Blocked moves per episode", "#ffb476"),
        ]
    ):
        offset = i * 360 + 38
        values = np.array([float(row[name]) for row in rows])
        low = np.floor(values.min() * 10) / 10 if i < 2 else 0
        high = np.ceil(values.max() * 10) / 10 if i < 2 else np.ceil(values.max() / 100) * 100
        high = max(high, low + 0.1)
        x = np.array([float(row["steps_total"]) / steps * 306 + offset for row in rows])
        y = 248 - (values - low) / (high - low) * 138
        parts.append(
            f'<text x="{offset}" y="69">{title}</text><text x="{offset + 306}" y="69" fill="{color}" text-anchor="end">{values[best]:.3f}</text>'
        )
        for level in (0, 0.5, 1):
            yy = 248 - 138 * level
            parts.append(
                f'<path d="M{offset} {yy}h306" stroke="#3a4e60"/><text x="{offset}" y="{yy - 5}" fill="#96abbe">{low + (high - low) * level:.2f}</text>'
            )
        line = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y))
        parts.append(
            f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2.4"/><circle cx="{x[best]}" cy="{y[best]}" r="4" fill="white"/>'
        )
        parts.append(
            f'<text x="{offset}" y="278">0</text><text x="{offset + 306}" y="278" text-anchor="end">{steps / 1e6:g}M steps</text>'
        )
    path.write_text("".join(parts) + "</svg>")


def tape(w, record):
    xy, e, remaining, human, take, hits, charged, rejected, adjusted = record
    links = [[[int(i), int(k)] for i, k in np.argwhere(row > 0)] for row in take]
    return {
        "xy": rounded(np.concatenate([np.broadcast_to(w.size / 2, (1, 6, 2)), xy])),
        "energy": rounded(np.vstack([np.full(6, 20.0), e])),
        "left": rounded(np.vstack([np.array(w.values), remaining])),
        "human": rounded(np.vstack([np.zeros_like(human[0]), human])),
        "hits": [0] + hits.sum(1).astype(int).tolist(),
        "checked": [0] + rejected.astype(int).tolist(),
        "adjusted": [0] + adjusted.astype(int).tolist(),
        "charge": [0] + rounded(charged.sum(1)),
        "links": [[]] + links,
    }


def rounded(v):
    return np.asarray(v, float).round(2).tolist()


def draw(directory, w, traces, source):
    curves(directory / "training.svg", w.name, source)
    # This file contains the source pedestrian positions. Keep it local.
    payload = {
        "city": w.name,
        "size": rounded(w.size),
        "poi": rounded(w.poi),
        "blocks": [rounded(p) for p in w.polygons],
        "stations": rounded(w.sites),
        "people": rounded(w.people),
        "runs": {k: tape(w, v) for k, v in traces.items()},
    }
    (directory / "replay.html").write_text(
        PAGE.replace("__DATA__", json.dumps(payload, separators=(",", ":"), allow_nan=False))
    )


PAGE = """<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human + Drone · Spatial crowdsourcing</title>
<style>
*{box-sizing:border-box}body{background:#08151f;color:#c7d8e5;font:15px system-ui;margin:18px auto;max-width:1420px;padding:0 20px}
header,nav,section,.bar,.line{display:flex;align-items:center;gap:14px}
header,.bar,.line{justify-content:space-between}header{margin:15px 0}h1,b{color:white}h1{font-size:23px;margin:4px 0}
small{color:#96b0c5}section{align-items:start}article{background:#102333;flex:1;min-width:0;border:1px solid #263b4a;border-radius:12px;overflow:hidden}
.bar,.line{padding:12px 16px;font-variant-numeric:tabular-nums}.line{font-size:14px;flex-wrap:wrap;gap:5px}label,b{white-space:nowrap}
canvas{width:100%;display:block}nav{margin:12px 0;flex-wrap:wrap}
select,button{padding:8px;background:#172e43;border:1px solid #3b5366;border-radius:7px;color:white;font-size:14px;cursor:pointer}
button{background:#72e3c1;color:#082b30;min-width:66px;font-weight:650}input{accent-color:#72e3c1;flex:1}output{text-align:right;min-width:124px;font-variant-numeric:tabular-nums}
@media(max-width:850px){section{flex-direction:column}article{width:100%}header{align-items:start;flex-direction:column}}
</style>
<header><div><small>FIELD REPLAY   /   FD-MAPPO   /   TRIAL 01</small><h1 id="title"></h1></div>
<div><span style="color:#68dec0">●</span> Remaining data &nbsp; <span style="color:#f6c070">◆</span> Participant &nbsp; <span style="color:#ff94bb">✚</span> Charger</div></header>
<nav><button id="play">Play</button><input type="range" id="time" min="0" max="100" value="24" aria-label="Time">
<output id="stamp"></output><label><input type="checkbox" id="people" checked> People</label>
<label><input type="checkbox" id="paths" checked> Paths</label></nav>
<section></section>
<p><small>Each step lasts 30 seconds. The circles shrink as people and aircraft collect data. Colored rays show actual aircraft transfers. Bars below the aircraft show remaining battery. Participants outside the field are omitted. Vetoed counts proposals replaced by hover. Adjusted counts local course corrections.</small></p>
<script>
const data=__DATA__, $=s=>document.querySelector(s), W=720,H=Math.round(W*data.size[1]/data.size[0]),scale=W/data.size[0],to=([x,y])=>[x*scale,H-y*scale],color=['#fddd87','#89baff','#fb9d87','#c8a4ff','#75ecd9','#fc91d1'],sum=a=>a.reduce((s,v)=>s+v,0);
$('#title').innerText=data.city+' · '+data.poi.length+' sites / '+data.people[0].length+' people / 6 UAVs';
let panels=['gradient','trained'].map(name=>{
 let node=document.createElement('article');$('section').append(node);
 node.innerHTML='<div class="bar"><select aria-label="Method">'+Object.keys(data.runs).map(k=>'<option>'+k+'</option>').join('')+'</select><b></b></div><canvas></canvas><div class="line"></div>';
 let sel=node.querySelector('select');sel.value=name;sel.onchange=draw;
 let canvas=node.querySelector('canvas');canvas.width=2*W;canvas.height=2*H;let ctx=canvas.getContext('2d');ctx.scale(2,2);return {node,sel,ctx};
});
function draw(){
 let t=+$('#time').value;$('#stamp').innerText=t+' / 100  ·  '+Math.floor(t/2)+(t%2?':30':':00');
 panels.forEach(({node,sel,ctx:g})=>{
 let r=data.runs[sel.value],xy=r.xy[t],total=sum(r.left[0]),got=total-sum(r.left[t]),human=sum(r.human[t]),pct=v=>(100*v/total).toFixed(1)+'%';
 node.querySelector('b').innerText=pct(got)+' collected';
 let status=sel.value.includes('preflight')?('Vetoed '+r.checked[t]+(sel.value.includes('local')?' / Adjusted '+r.adjusted[t]:'')):('Blocked '+r.hits[t]);
 node.querySelector('.line').innerHTML='People '+pct(human)+'<span>UAVs '+pct(got-human)+'</span><span>'+status+'</span><span>Recharged '+r.charge[t].toFixed(1)+'</span>';
 g.fillStyle='#0b1b28';g.fillRect(0,0,W,H);
 function line(points,c,w,fill){g.beginPath();points.forEach(a=>g.lineTo(...to(a)));g.strokeStyle=c;g.lineWidth=w;g.stroke();if(fill){g.fillStyle=fill;g.fill()}}
 function dot(x,y,r,c){g.beginPath();g.arc(x,y,r,0,2*Math.PI);g.fillStyle=c;g.fill()}
 data.blocks.forEach(b=>line([...b,b[0]],'#415a6c',.9,'#243a4a'));
 data.poi.forEach((p,i)=>{let [x,y]=to(p);dot(x,y,5,'#486679');dot(x,y,4.9*Math.sqrt(r.left[t][i]/r.left[0][i]),'#68dec0')});
 if($('#people').checked)data.people[Math.max(0,t-1)].forEach(p=>{let [x,y]=to(p);g.fillStyle='#f6c070';g.beginPath();g.moveTo(x-3,y);g.lineTo(x,y-4);g.lineTo(x+3,y);g.lineTo(x,y+4);g.fill()});
 data.stations.forEach(p=>{let [x,y]=to(p);dot(x,y,20*scale,'#ff94bb35');g.fillStyle='#ff94bb';g.fillRect(x-2,y-7,4,14);g.fillRect(x-7,y-2,14,4)});
 if($('#paths').checked)xy.forEach((p,i)=>line(r.xy.slice(0,t+1).map(frame=>frame[i]),color[i]+'be',2.2));
 r.links[t].forEach(([i,k])=>line([xy[i],data.poi[k]],'white',1.8));
 xy.forEach((p,i)=>{let [x,y]=to(p);dot(x,y,11,'#051420');dot(x,y,8,color[i]);g.fillStyle='#08151f';g.font='bold 12px sans-serif';g.fillText(i+1,x-3.6,y+4);g.fillRect(x-11,y+12,22,4);g.fillStyle=color[i];g.fillRect(x-11,y+12,22*r.energy[t][i]/20,4)});
 g.fillStyle='#ccd9e5';g.fillRect(14,H-14,100*scale,2);g.font='14px sans-serif';g.fillText('100 m',14,H-21);
 });
}
let timer;for(let el of document.querySelectorAll('input'))el.oninput=draw;
$('#play').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('#play').innerText='Play'}else{$('#play').innerText='Pause';timer=setInterval(()=>{$('#time').value=(+$('#time').value+1)%101;draw()},200)}};
draw();
</script>"""
