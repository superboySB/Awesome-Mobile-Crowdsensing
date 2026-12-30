"""Resolve stored car decisions against the original directed GraphML and render offline."""

import heapq
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import fetch, maps


def road_network(city):
    _, file, pairs, _ = fetch.checked(city)
    x0, y0, x1, y1, width, height = maps.AREA[city]

    def project(x, y):
        return ((y1 - float(y)) * width / (y1 - y0), (float(x) - x0) * height / (x1 - x0))

    tree = ET.parse(file)
    names = {k.get("id"): k.get("attr.name") for k in tree.findall("{*}key")}

    def fields(row):
        return {names[field.get("key")]: field.text for field in row}

    positions = {}
    for row in tree.iterfind(".//{*}node"):
        values = fields(row)
        positions[row.get("id")] = project(values["x"], values["y"])
    road = {i: {} for i in positions}
    for e in tree.iterfind(".//{*}edge"):
        a, b = e.get("source"), e.get("target")
        values = fields(e)
        dist = float(values["length"])
        if b in road[a] and road[a][b][0] <= dist:
            continue
        coords = [positions[a], positions[b]]
        geometry = values.get("geometry", "")
        if geometry.startswith("LINESTRING ("):
            coords = [project(*v.split()) for v in geometry[12:-1].split(",")]
        road[a][b] = (dist, coords)
    pairs = json.loads(pairs.read_text())
    nodes = list(pairs)

    def route(i, k):
        source, dst = nodes[i], nodes[k]
        q = [(0.0, source)]
        best = {source: 0.0}
        previous = {}
        while q:
            cost, here = heapq.heappop(q)
            if cost > best[here]:
                continue
            if here == dst:
                break
            for nxt, (length, _) in road[here].items():
                update = cost + length
                if update < best.get(nxt, np.inf):
                    previous[nxt] = here
                    best[nxt] = update
                    heapq.heappush(q, (update, nxt))
        if dst not in best or abs(best[dst] - pairs[source][dst]) > 1e-2:
            raise ValueError((source, dst, best.get(dst), pairs[source][dst]))
        result = [positions[dst]]
        while dst != source:
            prev = previous[dst]
            result = road[prev][dst][1][:-1] + result
            dst = prev
        return result

    return [line for neighbors in road.values() for _, line in neighbors.values()], route


def render(root):
    params = json.loads((root / "map.json").read_text())
    city = params["city"]
    mode = params.pop("relay_mode", "legacy")
    m = maps.read(**params)
    roads, route = road_network(city)
    traces = {}

    def rnd(x):
        return np.round(np.array(x, dtype=float), 1).tolist()

    for f in sorted(root.glob("*.npz")):
        with np.load(f, allow_pickle=False) as tape:
            nodes = np.concatenate((np.full((1, 2), int(m.center)), tape["nodes"]))
            paths = [
                [rnd(route(int(a), int(b))) for a, b in zip(nodes[:-1, i], nodes[1:, i])]
                for i in range(2)
            ]
            pos = np.concatenate(
                (
                    [np.array([m.bounds / 2, m.bounds / 2, m.nodes[m.center], m.nodes[m.center]])],
                    tape["pos"],
                )
            )
            traces[f.stem] = {
                "pos": rnd(pos),
                "relay": tape["relay"].tolist(),
                "paths": paths,
                "load": rnd(tape["load"]),
                "sent": rnd(tape["sent"]),
            }
    data = {
        "bounds": rnd(m.bounds),
        "roads": [rnd(seg) for seg in roads],
        "points": rnd(m.points),
        "city": city,
        "relay_mode": mode,
        "traces": traces,
    }
    (root / "replay.html").write_text(
        PAGE.replace(
            "/*DATA*/", json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
        )
    )


PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>空地协同 · h/i-MADRL</title>
<style>body{margin:3vh auto;width:min(1180px,95vw);font:16px system-ui;color:#182f3a;background:#eef1ed}section{display:flex;flex-wrap:wrap;gap:16px}
article{background:#fff;padding:1.2em;flex:1;min-width:min(320px,80vw);border-radius:12px}canvas{width:100%;background:#fafaf6;margin-top:1em}
select,button{padding:.45em;border:1px solid #bccace;border-radius:.4em;font:inherit;background:white}
input{width:65%;accent-color:#097766}nav{display:flex;align-items:center;gap:16px;margin-block:16px}footer{line-height:1.7;font-size:14px}</style>
<h1 id="title"></h1><section id="panels"></section><nav><button id="play">播放</button><input type="range" id="time" min="1" max="100" value="100"><output id="t"></output></nav>
<footer>蓝色圆点为无人机，橙色方块为地面车，虚线表示选中的中继。绿色点越大，剩余数据越多。图中车辆沿有向最短路行驶，数据在各时隙末处理。道路 © <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>。</footer>
<script>
const d=/*DATA*/,el=id=>document.getElementById(id),time=el('time');
el('title').textContent=d.city+'  /  '+d.points[0].length+(d.points.length>1?' 位移动用户':' 个聚类点')+'  /  '+d.relay_mode;
const cards=['full','greedy'].map(first=>{
 const panel=document.createElement('article'),sel=document.createElement('select'),c=document.createElement('canvas'),p=document.createElement('p');
 for(const k in d.traces)sel.add(new Option(k,k));if(first in d.traces)sel.value=first;
 c.width=1200;c.height=1200*d.bounds[0]/d.bounds[1];
 panel.append(sel,c,p);el('panels').append(panel);sel.onchange=draw;return {sel,c,p};
});
function draw(){
 const n=Number(time.value),i=n-1;el('t').value=n+' / 100';
 for(const {sel,c,p} of cards){
 const s=d.traces[sel.value],ctx=c.getContext('2d'),scale=c.width/d.bounds[1],xy=([a,b])=>[b*scale,a*scale],points=d.points[d.points.length>1?n:0];
 ctx.clearRect(0,0,c.width,c.height);
 function path(pts,color,size){ctx.beginPath();pts.forEach(a=>ctx.lineTo(...xy(a)));ctx.strokeStyle=color;ctx.lineWidth=size;ctx.stroke()}
 d.roads.forEach(a=>path(a,'#d4dcdb',2.7));
 points.forEach((pt,k)=>{const r=s.load[i][k]/2000;ctx.fillStyle=r?'#34967f':'#c9cfcb';ctx.beginPath();ctx.arc(...xy(pt),3+7*r,0,7);ctx.fill()});
 const pos=s.pos[n];
 for(let k=0;k<2;k++){
 path(s.pos.slice(0,n+1).map(a=>a[k]),'#2177b6aa',4);
 path(s.paths[k].slice(0,n).flat(),'#d36724bc',5);
 ctx.setLineDash([12,9]);path([pos[k],pos[s.relay[i][k]+2]],'#293742',2.4);ctx.setLineDash([]);
 }
 pos.forEach((pt,k)=>{const [x,y]=xy(pt);ctx.fillStyle=k<2?'#135699':'#c04f0d';ctx.beginPath();if(k<2){ctx.arc(x,y,14,0,7);ctx.fill()}else ctx.fillRect(x-13,y-13,26,26)});
 const total=s.load[i].reduce((a,b)=>a+b,0);p.textContent='采集 '+(100-total/points.length/20).toFixed(2)+'%　当步 '+s.sent[i].reduce((a,b)=>a+b,0).toFixed(1)+' Mbit';
 }}
let timer;time.oninput=draw;el('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;el('play').textContent='播放';return}if(+time.value===100)time.value=1;
el('play').textContent='暂停';timer=setInterval(()=>{time.value++;draw();if(+time.value===100)el('play').click()},240);draw()};draw();
</script></html>"""
if __name__ == "__main__":
    render(Path(sys.argv[1]))
