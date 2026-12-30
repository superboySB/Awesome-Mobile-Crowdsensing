"""Daily test roll-forward, retaining only coarse aggregate demand and ranking counts."""

import json
import sys
from datetime import date
from pathlib import Path

import jax
import numpy as np

from mcs.verify import MODEL, write

from .__main__ import data, restore, scores
from .model import rank


def coarse(cells):
    # Coarsen the 64x64 cells to 8x8 blocks before serializing any result.
    block = cells // 512 * 8 + cells % 64 // 8
    return np.bincount(block, minlength=64).reshape(8, 8).tolist()


def record():
    p = restore(MODEL)
    batch, centers, freq = data(2, True)

    @jax.jit
    def predict(x):
        regions = rank(p, x[:-2], centers, freq)[2]
        return (
            regions.argmax(-1),
            scores(p, x, centers, freq, "full"),
            scores(p, x, centers, freq, "frequent"),
        )

    n = len(batch[-1])
    chunks = [predict(tuple(t[np.arange(i, i + 128) % n] for t in batch)) for i in range(0, n, 128)]
    pred, model, frequent = jax.tree.map(lambda *x: np.concatenate(x)[:n], *chunks)
    dates = np.asarray(batch[-3])
    labels = np.asarray(batch[-1])
    # Merge the partial final day (six queries) into the previous one.
    days = np.minimum(dates, np.max(dates) - 1)
    frames = []
    for day in np.unique(days):
        take = days == day
        stats = {}
        for k, x in [("model", model), ("frequency", frequent)]:
            a = x[take]
            stats[k] = {
                "first": int(a[:, 0].sum()),
                "five": int(a[:, 1].sum()),
                "ten": int(a[:, 2].sum()),
                "reciprocal": float(a[:, 3].astype(float).sum()),
                "covered": int(a[:, 4].sum()),
            }
        frames.append(
            dict(
                begin=str(date.fromordinal(int(dates[take].min()))),
                end=str(date.fromordinal(int(dates[take].max()))),
                n=int(take.sum()),
                predicted=coarse(pred[take]),
                observed=coarse(labels[take]),
                area_first=int(model[take, 5].sum()),
                area_five=int(model[take, 6].sum()),
                **stats,
            )
        )
    return frames


def validate(d):
    rows = d["frames"]
    assert sum(f["n"] for f in rows) == 15576
    for i, f in enumerate(rows):
        assert f["n"] >= 50
        if i:
            assert rows[i - 1]["end"] < f["begin"]
        for key in ("predicted", "observed"):
            a = np.asarray(f[key])
            assert a.shape == (8, 8) and a.sum() == f["n"] and np.min(a) >= 0
        for key in ("model", "frequency"):
            r = f[key]
            assert 0 <= r["first"] <= r["five"] <= r["ten"] <= r["covered"] <= f["n"]
            assert r["first"] <= r["reciprocal"] <= r["covered"]
    expected = json.loads(MODEL.with_name("results.json").read_text())
    for k, method in [("model", "full"), ("frequency", "frequent")]:
        mrr = sum(f[k]["reciprocal"] for f in rows) / 15576
        np.testing.assert_allclose(mrr, expected[method]["mrr"], atol=1.0e-6)


def preview(frames):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1110 475" fill="#e6f5ff" font-family="sans-serif"><rect width="1110" height="475" fill="#112534"/>',
        '<text x="32" y="40" font-size="16" fill="#84d9d5">t-LOCPRED    /    STOCKHOLM   ·   GOWALLA</text>',
        '<text x="32" y="83" font-size="28" font-weight="bold">First visits across 15,576 held-out queries</text>',
    ]
    grids = [np.sum([f[k] for f in frames], axis=0) for k in ("observed", "predicted")]
    maximum = max(g.max() for g in grids)
    for i, (label, g) in enumerate(zip(("Observed areas", "ConvAOI · top area"), grids, strict=True)):
        x0 = 32 + 323 * i
        parts.append(f'<text x="{x0}" y="126" font-size="18">{label}</text>')
        for y, x in np.ndindex(8, 8):
            attr = f'x="{x0 + 35 * x}" y="{148 + 35 * y}" width="32" height="32" rx="4"'
            opacity = (np.log1p(g[y, x]) / np.log1p(maximum)) ** 2
            parts.append(
                f'<rect {attr} fill="#1d394a"/><rect {attr} fill="#73eee0" opacity="{opacity:.3f}"/>'
            )
    parts.append('<text x="679" y="126" font-size="18">Next place · mean reciprocal rank</text>')
    for i, (key, label, color) in enumerate(
        [("model", "Calendar memory", "#79ece4"), ("frequency", "Visit frequency", "#f6b163")]
    ):
        vals = [f[key]["reciprocal"] / f["n"] for f in frames]
        points = " ".join(
            f"{681 + 370 * t / 21:.1f},{335 - 520 * (n - 0.18):.1f}" for t, n in enumerate(vals)
        )
        mrr = sum(f[key]["reciprocal"] for f in frames) / 15576
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/><text x="680" y="{375 + 38 * i}" font-size="19" fill="{color}">{label}    ·    {mrr:.4f}</text>'
        )
    parts.append(
        '<text x="32" y="453" font-size="15" fill="#bbd8ec">8 × 8 aggregate display    ·    Model scores use 64 × 64 cells    ·    1–23 October 2010</text>'
    )
    return "".join(parts) + "</svg>"


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>t-LocPred · Stockholm</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{max-width:1120px;--accent:#187e83;background:#102532;color:#def6ff;margin:22px auto;padding:0 18px;font:15px system-ui;font-variant-numeric:tabular-nums}
header,main,.row{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
h1{font-size:27px;margin:8px 0}small{color:#a9cadd}b{color:#72e9dd}
article,section{background:#173242;border-radius:12px;padding:16px;margin-top:15px}article{flex:1;min-width:220px}
canvas{display:block;width:100%}article canvas{margin:15px 0}.row{margin:4px 0 10px} nav{display:flex;gap:12px;align-items:center;margin:18px 0;flex-wrap:wrap}button,select{font:inherit;border:1px solid var(--accent);border-radius:8px;background:none;color:inherit;line-height:30px;cursor:pointer;padding:0 12px}#play{color:white;background:var(--accent);min-width:80px}input{flex:1;min-width:60px;accent-color:var(--accent)}output{min-width:80px;text-align:center;font-variant-numeric:tabular-nums}</style>
<header><div><small>GOWALLA　 /　 STOCKHOLM　 · 　2010</small><h1>下一活跃日首次签到，落在哪个区域？</h1></div><span id="date"></span></header>
<nav><button id="play">播放</button><button id="back" aria-label="上一步">−</button><input type="range" id="time" aria-label="时间" min="0" value="0" step="1"><button id="next" aria-label="下一步">+</button><output id="step"></output></nav>
<main><article>实际首次签到<canvas id="observed" width="640" height="640"></canvas><small>向上为北，按 8 × 8 大区聚合</small></article>
<article>区域模型首选<canvas id="predicted" width="640" height="640"></canvas><small id="area"></small></article>
<article>首选次数偏差<canvas id="error" width="640" height="640"></canvas><small>橙色偏高，蓝色偏低，颜色按对数缩放</small></article></main>
<section><div class="row"><b>下一地点 · MRR</b><span id="ranks"></span></div>
<canvas width="2048" height="190" id="trend"></canvas><div class="row"><span style="color:#72e9dd">■ 日历记忆模型</span><span style="color:#f6b163">■ 历史频次</span><span id="hits"></span></div></section>
<p><small>预测已知查询日期与小时。每帧只展示汇总，末两天合并。图中区域与地点排名是两个不同的预测目标。热点颜色越浅表示次数越多。</small></p>
<script>const data=__TRACE__;
function draw(f,t){
 el("date").textContent=f.begin+(f.end===f.begin?"":" — "+f.end)+"　 · 　"+f.n+" 次查询";
 const max=Math.max(...f.observed.flat(),...f.predicted.flat());
 for(const id of ['observed','predicted','error']){
 const ctx=el(id).getContext('2d');ctx.font='23px system-ui';ctx.textAlign='center';
 for(let y=0;y<8;y++)for(let x=0;x<8;x++){
 const v=id==="error"?f.predicted[y][x]-f.observed[y][x]:f[id][y][x],c=id==="error"?(v>0?'250,164,78':'96,166,246'):'115,238,224';
 const w=Math.log1p(Math.abs(v))/Math.log1p(max);
 ctx.fillStyle="#203e50";ctx.fillRect(x*80,y*80,77,77);ctx.fillStyle="rgba("+c+","+w+")";ctx.fillRect(x*80,y*80,77,77);
 if(v){ctx.fillStyle=w>.62?"#0c2031":"#d8ebf6";ctx.fillText(v,x*80+38,y*80+49)}}}
 const pct=n=>(n/f.n*100).toFixed(1)+"%";
 el('area').textContent='原分辨率区域首选命中 '+pct(f.area_first);
 el('ranks').textContent="本期　模型 "+(f.model.reciprocal/f.n).toFixed(4)+"　/　频次 "+(f.frequency.reciprocal/f.n).toFixed(4);
 el("hits").textContent='地点首选 '+pct(f.model.first)+'　前五 '+pct(f.model.five)+'　候选覆盖 '+pct(f.model.covered);
 const ctx=el('trend').getContext('2d');ctx.clearRect(0,0,2048,190);ctx.lineWidth=5;
 for(const [key,color] of [["model","#72e9dd"],["frequency","#f6b163"]]){
 ctx.beginPath();ctx.strokeStyle=color;
 frames.forEach((r,i)=>ctx.lineTo(15+2018*i/(frames.length-1),182-390*r[key].reciprocal/r.n));ctx.stroke()}
 const x=15+2018*t/(frames.length-1);ctx.strokeStyle="white";ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(x,5);ctx.lineTo(x,185);ctx.stroke()
}
const el=id=>document.getElementById(id), s=el('time'), frames=data.frames;
s.max=frames.length-1;
let clock;
function show(){const t=+s.value;el('step').textContent=(t+1)+' / '+frames.length;draw(frames[t],t)}
function stop(){clearInterval(clock);clock=null;el('play').textContent='播放'}
el('play').onclick=()=>{if(clock)return stop();if(+s.value===frames.length-1){s.value=0;show()}el('play').textContent='暂停';
clock=setInterval(()=>{s.stepUp();show();if(+s.value===frames.length-1)stop()},480)};
el('next').onclick=()=>{stop();s.stepUp();show()};el('back').onclick=()=>{stop();s.stepDown();show()};
s.oninput=()=>{stop();show()};show();
</script></html>"""

if __name__ == "__main__":
    rows = record()
    cfg = json.loads(MODEL.with_name("config.json").read_text())
    with np.load(MODEL, allow_pickle=False) as a:
        selected = int(a["step"])
    write(
        Path(sys.argv[1]),
        "t-LocPred + first-visit calendar attention",
        cfg["seed"],
        rows,
        PAGE,
        preview(rows),
        selected=selected,
        queries=sum(f["n"] for f in rows),
        timezone="Europe/Stockholm",
    )
