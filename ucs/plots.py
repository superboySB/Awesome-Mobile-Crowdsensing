"""Standalone maps in the local UCS metric frame, with no invented georeferencing."""

import csv
import json

import numpy as np

from .env import T

COLORS = ["#10ddc6", "#f8b05c", "#a392ff"]


def curve(path, out):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    points = np.array(
        [[float(r[key]) for key in ("steps", "weighted_bar", "violation", "collect")] for r in rows]
    )
    selected = np.argmin(points[:, 1])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1110 268" width="1110" height="268" font-family="sans-serif" fill="#d6e7f5">',
        '<rect width="1110" height="268" rx="14" fill="#0d2034"/>',
    ]
    for i, label in enumerate(("Weighted threshold AoI", "Violation rate", "Packet collection")):
        x = 35 + 367 * i + 295 * points[:, 0] / points[-1, 0]
        value = points[:, i + 1] * (1 if i == 0 else 100)
        high = value.max() * 1.05
        y = 211 - 143 * value / high
        line = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y, strict=True))
        title = f"{label}   {value[selected]:.1f}" + ("%" if i else "")
        svg.extend(
            [
                f'<text x="{x[0]}" y="38" font-size="18">{title}</text>',
                f'<path d="M{x[0]} 68h295M{x[0]} 139h295M{x[0]} 211h295" stroke="#33465e"/>',
                f'<polyline points="{line}" fill="none" stroke="{COLORS[i]}" stroke-width="3"/>',
                f'<circle cx="{x[selected]}" cy="{y[selected]}" r="5" fill="white"/>',
                f'<text x="{x[0]}" y="239">0</text><text text-anchor="end" x="{x[-1]}" y="239">{points[-1, 0] / 1e6:.3f}M steps</text>',
            ]
        )
    out.write_text("".join(svg) + "</svg>\n")


def draw(out, w, runs, training):
    size = np.asarray(w.size, dtype=float)
    if training.exists():
        curve(training, out / "training.svg")
    payload = {
        "city": w.name,
        "size": size.round(2).tolist(),
        "points": np.asarray(w.points, dtype=float).round(1).tolist(),
        "zones": np.asarray(w.zones, dtype=float).round(1).tolist(),
        "runs": runs,
        "colors": COLORS,
        "T": T,
    }
    (out / "replay.html").write_text(
        HTML.replace("/*data*/", json.dumps(payload, separators=(",", ":"))), encoding="utf8"
    )


HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>三机感知 · 逐包回放</title>
<style>
body{background:#081829;color:#d5e7f5;font:15px/1.6 system-ui,sans-serif;margin:0}
main{max-width:1380px;padding:24px;margin:auto}
h1{font-size:clamp(21px,3vw,30px);margin:0}
small{letter-spacing:.12em;color:#4be0ce}nav,header,section{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
nav,article{padding:15px;background:#12293f;border-radius:14px}
button,select{color:inherit;background:#173550;padding:6px 14px;border:1px solid #587593;border-radius:6px;cursor:pointer;font:inherit}
input{flex:1;min-width:120px;accent-color:#4be0ce}#play{color:#081829;background:#4be0ce}
#pair{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:15px 0}
canvas{width:100%;display:block;background:#081829;border-radius:8px;margin:12px 0}
p,output{font-variant-numeric:tabular-nums;color:#acc2d9}aside{display:flex;justify-content:space-between;color:#acc2d9;gap:8px;flex-wrap:wrap}
b{font-size:20px;color:white;display:block}section{justify-content:space-between}
@media(max-width:900px){#pair{grid-template-columns:1fr}main{padding:12px}article{padding:12px}nav{gap:6px}button{padding:5px 8px}}
</style><main>
<small>UCS · THRESHOLD AOI</small><h1 id="city"></h1>
<p>标准起点，第 0 号配对样本。各机轨迹用不同颜色表示。白色连线为本步成功传输，红点为超过 100 步未获服务的感知点，红色多边形为禁飞区。</p>
<nav><button id="play">播放</button><button id="back">−1</button><button id="next">+1</button>
<input id="time" type="range" min="0" max="240" aria-label="回放时间">
<output id="clock"></output>
<select id="speed" aria-label="速度"><option value="400">2.5 步/秒</option><option selected value="100">10 步/秒</option><option value="50">20 步/秒</option></select></nav>
<div id="pair"></div>
<p>每步 20 秒。轨迹图使用原始场景的局部米制坐标。下方红线为每步超阈点占比，纵轴为 0 到 100%。点击图面下方的曲线可跳转。AoI 评测按生成时间与传输时刻积分，超阈检查按最后一次服务时刻计算。</p></main>
<script>
const d=/*data*/;
const $=id=>document.getElementById(id),cards=[];
$("city").textContent=(d.city==="bj"?"北京":"旧金山")+" · 三机感知与数据传输";
let t=d.T,timer;
function render(c){
 const r=d.runs[c.select.value],ctx=c.ctx,W=640,H=460;
 const s=Math.min(600/d.size[0],340/d.size[1]),X=p=>[320+(p[0]-d.size[0]/2)*s,184-(p[1]-d.size[1]/2)*s];
 function path(points,col,w,fill){
   ctx.beginPath();for(const p of points)ctx.lineTo(...p);
   if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill()}
   ctx.strokeStyle=col;ctx.lineWidth=w;ctx.stroke();
 }
 function dot(p,rad,col){
   ctx.beginPath();ctx.arc(...X(p),rad,0,7);ctx.fillStyle=col;ctx.fill()
 }
 ctx.setTransform(2,0,0,2,0,0);ctx.clearRect(0,0,W,H);
 const [w,h]=d.size;
 path([[0,0],[w,0],[w,h],[0,h]].map(X),"#436486",1,"#10253b");
 for(const poly of d.zones)path(poly.map(X),"#d27878",1.4,"#633e4b");
 const bad=new Set(r.overdue[t]);
 d.points.forEach((p,i)=>dot(p,bad.has(i)?3.1:2.2,bad.has(i)?"#ff696e":"#8ca8c5"));
 for(const [i,j] of r.links[t])path([X(r.points[t][i]),X(d.points[j])],"#ffffffb5",1.4);
 d.colors.forEach((color,i)=>{
   path(r.points.slice(0,t+1).map(p=>X(p[i])),color+"99",1.6);
   dot(r.points[t][i],6,"#081829");dot(r.points[t][i],4.5,color);
 });
 path([[20,436],[620,436]],"#3b5c75",1);
 path(r.overdue.map((v,k)=>[20+600*k/d.T,436-64*v.length/d.points.length]),"#ff777b",2);
 const x=20+600*t/d.T;path([[x,372],[x,439]],"white",1);
 c.status.textContent="本步传输 "+r.links[t].reduce((s,x)=>s+x[2],0)+" 包";
 c.values[0].textContent=bad.size+" / "+d.points.length;
 c.values[1].textContent=r.links.slice(0,t+1).flat().reduce((s,x)=>s+x[2],0);
 c.values[2].textContent=(r.energy[t].reduce((a,b)=>a+b,0)/3/7192.8).toFixed(1)+"%";
}
for(const name of ["patrol","trained"]){
 const a=document.createElement("article");$("pair").append(a);
 a.innerHTML='<section><select aria-label="策略"></select><span></span></section><canvas width="1280" height="920"></canvas><aside><div>当前超阈点<b></b></div><div>累计传输包数<b></b></div><div>平均剩余电量<b></b></div></aside>';
 const canvas=a.querySelector("canvas");
 const c={select:a.querySelector("select"),status:a.querySelector("span"),ctx:canvas.getContext("2d"),values:a.querySelectorAll("b")};
 for(const k of Object.keys(d.runs))c.select.add(new Option(k,k));
 c.select.value=name;c.select.onchange=()=>render(c);
 canvas.onclick=e=>{if(e.offsetY>canvas.clientHeight*.79)move((e.offsetX/canvas.clientWidth*640-20)*d.T/600)};
 cards.push(c)
}
function seek(i){t=Math.max(0,Math.min(d.T,Math.round(i)));$("clock").textContent=t+" / "+d.T+" · "+20*t+" s";$("time").value=t;cards.forEach(render)}
function move(i){clearTimeout(timer);timer=null;$("play").textContent="播放";seek(i)}
function tick(){seek(t+1);if(t>=d.T)return move(t);timer=setTimeout(tick,+$("speed").value)}
$("play").onclick=()=>{if(timer)return move(t);if(t===d.T)seek(0);$("play").textContent="暂停";timer=setTimeout(tick,+$("speed").value)};
$("time").oninput=()=>move(+$("time").value);$("back").onclick=()=>move(t-1);$("next").onclick=()=>move(t+1);seek(t);
</script></html>"""
