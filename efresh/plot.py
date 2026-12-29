"""Create an offline shared-clock trace of the original 500 slots."""

import json
import sys
from pathlib import Path

import numpy as np

from .mission import BITS, POS, WALLS


def render(root):
    traces = {}
    for path in root.glob("*.npz"):
        with np.load(path, allow_pickle=False) as tape:
            traces[path.stem] = {
                "pos": np.round(tape["pos"].astype(float), 2).tolist(),
                "delivery": np.round(
                    tape["collected"].sum(1).cumsum() / float(BITS.sum()) * 100, 3
                ).tolist(),
                "energy": np.round(tape["energy"].sum(1).cumsum() / 1000, 3).tolist(),
                "collisions": tape["collision"].sum(1).cumsum().tolist(),
            }
    data = json.dumps(
        {"traces": traces, "walls": WALLS.tolist(), "points": POS.tolist()},
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", r"\u003c")
    (root / "replay.html").write_text(PAGE.replace("/*data*/", data))


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>eFresh · 基站回传</title>
<style>body{margin:4vh auto;width:min(94vw,1120px);font:16px system-ui;color:#192d36;background:#f5f6f2}
article{background:white;padding:16px;border-radius:12px;flex:1;min-width:min(320px,75vw)}
section{display:flex;gap:1rem;flex-wrap:wrap}canvas{width:100%;aspect-ratio:1}
input{width:70%;accent-color:#177268}select,button{font:inherit;padding:.5rem;border:1px solid #ced6d7;background:white;border-radius:6px}
footer{color:#465963;margin:18px 0}output{margin-left:16px}</style>
<h1>eFresh · 基站回传</h1><p>1 km × 1 km　/　256 个传感器　/　1 个基站</p>
<section id="panels"></section><footer><button id="play">播放</button> <input id="tick" type="range" min="0" max="499" value="499">
<output id="time"></output></footer><p>方块为障碍物，黄色十字为基站。圆圈表示 60 米采集半径，轨迹来自两架无人机的实际执行记录。</p>
<script>const d=/*data*/;let timer=null;
const cards=['learned','greedy'].map(first=>{
const a=document.createElement('article'),sel=document.createElement('select'),p=document.createElement('p'),canvas=document.createElement('canvas');
for(const k of Object.keys(d.traces))sel.add(new Option(k,k));sel.value=first;sel.onchange=draw;
canvas.width=canvas.height=1000;a.append(sel,p,canvas);panels.append(a);return {sel,p,ctx:canvas.getContext('2d')}});
function draw(){const t=Number(tick.value);time.textContent=(t+1)+' / 500';
for(const {sel,p,ctx:g} of cards){const r=d.traces[sel.value];
p.textContent='交付 '+r.delivery[t].toFixed(2)+'%  ·  '+r.energy[t].toFixed(1)+' kJ  ·  受阻 '+r.collisions[t]+' 次';
g.fillStyle='#112937';g.fillRect(0,0,1000,1000);g.fillStyle='#9bacb8';
for(const [x,y,u,v] of d.walls)g.fillRect(x,1000-v,u-x,v-y);
for(const [x,y] of d.points){g.beginPath();g.arc(x,1000-y,4,0,7);g.fill()}
g.fillStyle='#ffd064';g.fillRect(495,480,10,40);g.fillRect(480,495,40,10);
r.pos[t].forEach(([x,y],i)=>{g.strokeStyle=g.fillStyle=['#41e6c8','#ff946e'][i%2];g.lineWidth=3;g.beginPath();g.moveTo(500,500);
for(const frame of r.pos.slice(0,t+1))g.lineTo(frame[i][0],1000-frame[i][1]);g.stroke();
g.beginPath();g.arc(x,1000-y,60,0,7);g.stroke();g.beginPath();g.arc(x,1000-y,10,0,7);g.fill()})}}
tick.oninput=draw;play.onclick=()=>{if(timer){clearInterval(timer);timer=null;play.textContent='播放';return}
if(tick.value==499)tick.value=0;draw();play.textContent='暂停';timer=setInterval(()=>{tick.stepUp();draw();if(tick.value==499)play.click()},65)};draw()</script></html>"""

if __name__ == "__main__":
    render(Path(sys.argv[1]))
