"""Rolling 15-second SF forecasts from the selected adaptive attention weights."""

import json
import sys
from pathlib import Path

import jax
import numpy as np

from mcs.train import digest, load
from mcs.verify import MODEL, write

from .__main__ import split
from .model import forecast, frames, initial


def record():
    settings = json.loads(MODEL.with_name("config.json").read_text())
    if digest(MODEL) != settings["sha256"]:
        raise ValueError("Network digest mismatch")
    params = load(MODEL, initial(settings["seed"], True))
    x = frames("sf")
    _, _, test = split(x)
    hist = test[:, :4]
    predict = jax.jit(lambda p, inputs, prior: forecast(p, inputs, True, prior))
    raw, att = jax.device_get(predict(params, hist, x[:72].mean(0)))
    series = []
    for i, y in enumerate(test[:, 4:]):
        row = {
            "slot": 101 + i,
            "history": [97 + i, 100 + i],
            "last": hist[i, -1].astype(int).tolist(),
            "truth": y[0].astype(int).tolist(),
            "prediction": np.round(raw[i, 0].astype(float), 6).tolist(),
            "attention": att[i].tolist(),
            "rmse": np.sqrt(((raw[i] - y) ** 2).mean((1, 2, 3))).tolist(),
            "persistence": np.sqrt(((hist[i, -1] - y) ** 2).mean((1, 2, 3))).tolist(),
        }
        series.append(row)
    with np.load(MODEL, allow_pickle=False) as weights:
        selected = int(weights["step"])
    return series, settings["seed"], selected


def validate(d):
    assert len(d["frames"]) == 16
    for i, row in enumerate(d["frames"]):
        assert row["slot"] == 101 + i and row["history"] == [97 + i, 100 + i]
        target = np.array(row["truth"])
        assert target.shape == (32, 32, 2)
        assert target[..., 0].sum() == target[..., 1].sum()
        if i:
            np.testing.assert_array_equal(row["last"], d["frames"][i - 1]["truth"])
        for k, score in [("prediction", "rmse"), ("last", "persistence")]:
            value = np.sqrt(np.mean((np.asarray(row[k]) - target) ** 2))
            np.testing.assert_allclose(value, row[score][0], atol=1e-6)
        np.testing.assert_allclose(np.array(row["attention"]).sum(-1), 1, atol=1e-6)


def preview(series):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1110 527" fill="#14343c" font-family="sans-serif"><rect width="1110" height="527" fill="#f2f7f5"/>',
        '<text x="30" y="33" font-size="15" fill="#097967">ATTCONVLSTM   /   SAN FRANCISCO   ·   15-SECOND INTERVALS</text>',
        '<text x="30" y="72" font-size="27" font-weight="bold">Arrivals by cell across 16 rolling forecasts</text>',
    ]
    targets = np.array([f["truth"] for f in series])[..., 0].sum(0)
    estimates = np.array([f["prediction"] for f in series])[..., 0].sum(0)
    for n, (title, v) in enumerate(
        [("Measured", targets), ("Forecast", estimates), ("Forecast minus measured", estimates - targets)]
    ):
        start = 30 + n * 362
        parts.append(f'<text x="{start}" y="116" font-size="19">{title}</text>')
        for y, x in np.ndindex(32, 32):
            tone = ("#c45528" if v[y, x] > 0 else "#2576be") if n == 2 else "#006758"
            opacity = min(1, abs(v[y, x]) / (6 if n == 2 else 24)) ** 0.6
            parts.append(
                f'<rect x="{start + 10.1 * x:.1f}" y="{139 + 10.1 * y:.1f}" width="9.5" height="9.5" fill="{tone}" opacity="{opacity:.3f}"/>'
            )
    parts.append(
        '<text x="30" y="499" font-size="15">Test slots 101–116   ·   Each forecast sees only the past four fields and training means. Orange indicates overestimation.</text>'
    )
    return "".join(parts) + "</svg>"


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>SF · 15 秒流量预测</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{--accent:#007863;max-width:1150px;padding:0 20px;margin:22px auto;background:#f2f7f5;color:#183c41;font:15px system-ui;font-variant-numeric:tabular-nums}
header,main{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}h1{font-size:28px;margin:8px 0}
section,article{background:white;border-radius:12px;padding:14px;box-sizing:border-box}article{flex:1;min-width:240px}
section{margin:14px 0}canvas{width:100%;display:block;margin:12px 0}small{color:#517277}h3{margin:0}
#horizon{display:flex;gap:18px;margin-top:8px;flex-wrap:wrap}#horizon div{flex:1}
i{display:block;height:6px;border-radius:4px;margin-top:6px}nav{display:flex;gap:12px;align-items:center;margin:18px 0;flex-wrap:wrap}button,select{font:inherit;border:1px solid var(--accent);border-radius:8px;background:none;color:inherit;line-height:30px;cursor:pointer;padding:0 12px}#play{color:white;background:var(--accent);min-width:80px}input{flex:1;min-width:60px;accent-color:var(--accent)}output{min-width:80px;text-align:center;font-variant-numeric:tabular-nums}</style>
<header><div><small>ATTCONVLSTM  /  SAN FRANCISCO  ·  32 × 32</small><h1>每隔 15 秒预测下一帧跨格流量</h1></div>
<select id="kind"><option>流入</option><option>流出</option></select></header>
<nav><button id="play">播放</button><button id="back" aria-label="上一步">−</button><input type="range" id="time" aria-label="时间" min="0" value="0" step="1"><button id="next" aria-label="下一步">+</button><output id="step"></output></nav>
<section id="times"></section>
<main id="maps"></main>
<section><small>五步滚动预测，两通道合计 RMSE　<span style="color:#007863">■ 注意力模型</span>　<span style="color:#c67531">■ 保持最后一帧</span></small><div id="horizon"></div></section>
<small>只显示目标时隙的汇总栅格。深绿色代表更大流量。误差为预测减实测，橙色偏高、蓝色偏低。每格 2 次通行时颜色饱和。</small>
<script>const data=__TRACE__;
const cards=['上一时隙','模型预测','实测','预测误差'].map(label=>{
 const div=document.createElement('article');div.innerHTML='<h3>'+label+'</h3><canvas width="512" height="512"></canvas><span></span>';
 document.getElementById("maps").appendChild(div);return div});
function draw(f,t){
 const k=el("kind").selectedIndex;
 el("times").textContent="观测时隙 "+f.history.join(" 至 ")+"　 · 　目标 "+f.slot+"　 · 　首步注意力按从早到晚排列　"+f.attention[0].map(v=>(100*v).toFixed(1)+"%").join("　");
 cards.forEach((card,i)=>{
  let sum=0,sq=0;
  const ctx=card.querySelector("canvas").getContext("2d");
  for(let y=0;y<32;y++)for(let x=0;x<32;x++){
   const p=f.prediction[y][x][k],v=[f.last[y][x][k],p,f.truth[y][x][k],p-f.truth[y][x][k]][i];sum+=v;sq+=v*v;
   const tone=i===3?(v>0?"194,74,32":"36,94,176"):"0,102,84";
   ctx.fillStyle="#eff3f1";ctx.fillRect(16*x,16*y,16,16);
   ctx.fillStyle="rgba("+tone+","+Math.min(1,Math.sqrt(Math.abs(v)/2))+")";ctx.fillRect(16*x,16*y,15,15)}
   card.querySelector("span").textContent=i===3?"单通道 RMSE "+Math.sqrt(sq/1024).toFixed(4):"总量 "+sum.toFixed(1)});
 el("horizon").innerHTML=f.rmse.map((v,i)=>'<div>+'+15*(i+1)+' s　'+v.toFixed(3)+' / '+f.persistence[i].toFixed(3)+'<i style="background:#007863;width:'+100*v+'%"></i><i style="background:#c67531;width:'+100*f.persistence[i]+'%"></i></div>').join('')
}
const el=id=>document.getElementById(id), s=el('time'), frames=data.frames;
s.max=frames.length-1;
let clock;
function show(){const t=+s.value;el('step').textContent=(t+1)+' / '+frames.length;draw(frames[t],t)}
function stop(){clearInterval(clock);clock=null;el('play').textContent='播放'}
el('play').onclick=()=>{if(clock)return stop();if(+s.value===frames.length-1){s.value=0;show()}el('play').textContent='暂停';
clock=setInterval(()=>{s.stepUp();show();if(+s.value===frames.length-1)stop()},480)};
el('next').onclick=()=>{stop();s.stepUp();show()};el('back').onclick=()=>{stop();s.stepDown();show()};
s.oninput=()=>{stop();show()};show();el("kind").oninput=show;
</script></html>"""
if __name__ == "__main__":
    sequence, seed, selected = record()
    write(
        Path(sys.argv[1]),
        "Adaptive AttConvLSTM",
        seed,
        sequence,
        PAGE,
        preview(sequence),
        selected=selected,
        city="sf",
        horizon=5,
        stride_seconds=15,
    )
