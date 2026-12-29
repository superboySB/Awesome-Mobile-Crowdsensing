"""A compact, offline view of all test windows and horizons."""

import json
import sys
from pathlib import Path

import numpy as np


def render(folder):
    with np.load(folder / "test.npz", allow_pickle=False) as data:
        methods = [
            "truth",
            "attention",
            "calibrated",
            "linear",
            "training-mean",
            "last",
            "past-mean",
            "last-hidden",
        ]
        content = {name: np.round(data[name].astype(float), 3).tolist() for name in methods}
    (folder / "index.html").write_text(
        HTML.replace("/*series*/", json.dumps(content, separators=(",", ":"), allow_nan=False))
    )


HTML = """<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8"><title>网格流量 · 逐步预测</title>
<style>body{margin:4vh auto;color:#20313b;background:#f3f6f5;font:16px system-ui;width:min(1080px,96vw)}
nav{display:flex;align-items:center;gap:1em;flex-wrap:wrap}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px}
article{background:white;padding:16px;border-radius:1em}canvas{width:100%;display:block}select{font:inherit;padding:6px}
input{accent-color:#19745c}footer{margin:1em auto}small{display:inline-block;padding:.4em 0}</style>
<h1>网格流量 · 逐步预测</h1><nav><select id="method"></select><select id="kind"><option>流入</option><option>流出</option></select>
<label>窗口 <input type="range" min="1" max="16" id="start" value="1"></label><label>预测步 <input type="range" min="1" max="5" id="h" value="1"></label></nav>
<p id="stat"></p><section id="cards"></section><footer>每格为 15 秒内跨网格的用户数。绿色越深，流量越大。误差图中红色表示预测偏高，蓝色表示偏低。颜色在每格 2 人处饱和。</footer>
<script>const data=/*series*/,el=id=>document.getElementById(id);
Object.keys(data).slice(1).forEach(k=>el('method').add(new Option(k,k)));el('method').value='calibrated';
const panels=['实测','预测','预测 − 实测'].map(label=>{const a=document.createElement('article'),c=document.createElement('canvas'),title=document.createElement('h3'),s=document.createElement('small');c.width=c.height=640;title.textContent=label;a.append(title,c,s);el('cards').append(a);return [c.getContext('2d'),s]});
function draw(){
 const n=el('start').value-1,h=el('h').value-1,kind=el('kind').selectedIndex;
 const y=data.truth[n][h],p=data[el('method').value][n][h];
 el('stat').textContent='观测时隙 '+(n+97)+' – '+(n+100)+'，预测第 '+(h+1)+' 步，即第 '+(n+101+h)+' 个时隙';
 panels.forEach(([ctx,cap],k)=>{let sum=0,sq=0;
 for(let r=0;r<32;r++)for(let c=0;c<32;c++){
 const a=y[r][c][kind],b=p[r][c][kind],v=[a,b,b-a][k];sum+=v;sq+=v*v;
 const color=k===2?(v>0?'198,68,32':'31,94,169'):'0,95,88';
 ctx.fillStyle='#f0f3f2';ctx.fillRect(c*20,r*20,20,20);
 ctx.fillStyle='rgba('+color+','+Math.min(1,Math.sqrt(Math.abs(v)/2))+')';ctx.fillRect(c*20,r*20,19,19);
 }cap.textContent=k===2?'RMSE '+Math.sqrt(sq/1024).toFixed(4):'合计 '+sum.toFixed(1)+' 人';});
}
document.querySelectorAll('select,input').forEach(x=>x.oninput=draw);draw()</script></html>"""
if __name__ == "__main__":
    render(Path(sys.argv[1]))
