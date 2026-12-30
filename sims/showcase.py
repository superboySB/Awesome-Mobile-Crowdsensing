"""Recompute every eligible test review. Publish only chronological weekly aggregates."""

import json
import sys
from pathlib import Path

import numpy as np

from mcs.train import digest
from mcs.verify import MODEL, write

from . import data, report, train

PERSONAL = MODEL.parent.parent / "personal_trend" / "best.npz"


CATEGORIES = [
    "影碟",
    "图书",
    "美妆",
    "音乐",
    "旅行",
    "餐饮",
    "运动",
    "娱乐",
    "健康",
    "咖啡厅",
    "购物",
    "网络",
    "软件",
    "家居",
    "教育",
    "汽车",
    "家电",
    "通信",
    "电子",
    "乐器",
    "电脑",
    "相机",
    "家庭",
    "游戏",
    "服饰",
    "成人用品",
    "办公",
    "金融",
]


def summary(output, labels):
    order = np.argsort(-output, axis=1, kind="stable")
    position = (order == labels[:, None]).argmax(1) + 1
    return {
        "first": np.bincount(order[:, 0], minlength=data.CLASSES).tolist(),
        "ranks": np.bincount(position, minlength=data.CLASSES + 1)[1:].tolist(),
        "mrr": float((1 / position).mean()),
        "top1": int((position == 1).sum()),
        "top5": int((position <= 5).sum()),
    }


def record():
    dataset = data.arrays()
    cfg, _, p, details = report.restore(MODEL.parent, data.digest(dataset))
    items = train.split(dataset, cfg.graph, "test", cfg.adaptive)
    prediction = np.asarray(train.logits(p, train.predictor(cfg), items))
    pcfg, _, other, _ = report.restore(PERSONAL.parent, data.digest(dataset))
    references = train.split(dataset, pcfg.graph, "test", pcfg.adaptive)
    personal = np.asarray(train.logits(other, train.predictor(pcfg), references))
    baseline = np.asarray(report.baselines(dataset)["frequency"])
    section = data.bounds(dataset["time"])["test"]
    labels = dataset["label"][section]
    dates = dataset["time"][section].astype("datetime64[s]").astype("datetime64[D]")
    weeks = (dates - dates[0]).astype(int) // 7
    frames = []
    for i in np.unique(weeks):
        take = weeks == i
        observed = labels[take]
        row = {
            "week": int(i + 1),
            "begin": str(dates[take][0]),
            "end": str(dates[take][-1]),
            "n": int(take.sum()),
            "actual": np.bincount(observed, minlength=data.CLASSES).tolist(),
            "model": summary(prediction[take], observed),
            "personal": summary(personal[take], observed),
            "frequency": summary(baseline[take], observed),
        }
        frames.append(row)
    return frames, details


def validate(data):
    frames = data["frames"]
    assert digest(PERSONAL) == data["comparison_sha256"]
    aggregate = json.loads((MODEL.parent.parent / "revised" / "summary.json").read_text())["scores"]
    for field, key in [("model", "trend"), ("personal", "personal_trend"), ("frequency", "frequency")]:
        mrr = sum(f["n"] * f[field]["mrr"] for f in frames) / 53010
        np.testing.assert_allclose(mrr, aggregate[key]["mrr"], atol=1e-7)
    assert len(data["categories"]) == 28 and sum(f["n"] for f in frames) == 53010
    for i, row in enumerate(frames):
        assert row["week"] == i + 1 and row["n"] == sum(row["actual"]) and row["n"] >= 20
        if i:
            assert frames[i - 1]["end"] < row["begin"]
        for k in ("model", "frequency", "personal"):
            s = row[k]
            assert len(s["ranks"]) == 28 and sum(s["ranks"]) == sum(s["first"]) == row["n"]
            assert s["ranks"][0] == s["top1"] and sum(s["ranks"][:5]) == s["top5"]
            np.testing.assert_allclose(
                s["mrr"], (np.array(s["ranks"]) / np.arange(1, 29)).sum() / row["n"]
            )


def svg(frames):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 480" fill="#293747" font-family="sans-serif"><rect width="1100" height="480" fill="#f6f4f0"/>',
        '<text x="44" y="40" font-size="15" fill="#77614e">SIMS   /   CIAO REVIEWS    ·    CHRONOLOGICAL TEST</text>',
        '<text x="44" y="82" font-size="28" font-weight="bold">Which category will people review next?</text>',
    ]
    for i in range(6):
        y = 367 - i * 43
        parts.append(
            f'<path d="M83 {y}H1040" stroke="#dcdad0"/><text x="37" y="{y + 5}" font-size="15">{0.45 + i * 0.05:.2f}</text>'
        )
    for i, (name, color, title) in enumerate(
        [("frequency", "#b7843f", "Personal frequency"), ("model", "#006c79", "Adaptive social DNC")]
    ):
        numbers = [f[name]["mrr"] for f in frames]
        avg = np.average(numbers, weights=[f["n"] for f in frames])
        pts = " ".join(
            f"{83 + 957 * j / (len(frames) - 1):.1f},{367 - (v - 0.45) * 860:.1f}"
            for j, v in enumerate(numbers)
        )
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round"/>'
        )
        parts.append(
            f'<text x="{83 + i * 434}" y="121" font-size="19" font-weight="bold" fill="{color}">{title}  ·  MRR {avg:.5f}</text>'
        )
    for i in np.linspace(0, len(frames) - 1, 6, dtype=int):
        parts.append(
            f'<text x="{83 + 957 * i / (len(frames) - 1)}" y="409" font-size="15" text-anchor="middle">{frames[i]["begin"]}</text>'
        )
    return (
        "".join(parts)
        + '<text x="44" y="451" font-size="15">Weekly mean reciprocal rank on 53,010 targets. The summary weights each review equally.</text></svg>'
    )


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>SIMS · Ciao 周度兴趣</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{max-width:1120px;--accent:#006c79;background:#f6f4f0;margin:28px auto;color:#263649;padding:0 20px;font:15px system-ui;font-variant-numeric:tabular-nums}
h1{font-size:27px;margin:8px 0}b{color:#006c79}small{color:#526571}
header,main{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
section{background:white;padding:16px;border-radius:10px;margin-bottom:12px}
#bars{min-height:280px;display:flex;align-items:flex-end;justify-content:space-around;padding:6px 0}
div.group{width:3%;display:flex;flex-direction:column;align-items:center}
span.columns{height:215px;width:100%;display:flex;gap:1px;align-items:flex-end;justify-content:center}
i{display:inline-block;width:26%;border-radius:2px 2px 0 0}
em{font-style:normal;writing-mode:vertical-rl;font-size:14px;margin-top:6px;height:62px}
canvas{width:100%;display:block}#totals{font-size:16px} nav{display:flex;gap:12px;align-items:center;margin:18px 0;flex-wrap:wrap}button,select{font:inherit;border:1px solid var(--accent);border-radius:8px;background:none;color:inherit;line-height:30px;cursor:pointer;padding:0 12px}#play{color:white;background:var(--accent);min-width:80px}input{flex:1;min-width:60px;accent-color:var(--accent)}output{min-width:80px;text-align:center;font-variant-numeric:tabular-nums}</style>
<header><div><small>SIMS　/　CIAO　 · 　28 CATEGORIES</small><h1>每周评分类别，模型能猜对多少？</h1></div><span id="date"></span></header>
<nav><button id="play">播放</button><button id="back" aria-label="上一步">−</button><input type="range" id="time" aria-label="时间" min="0" value="0" step="1"><button id="next" aria-label="下一步">+</button><output id="step"></output></nav>
<section><select id="method"><option value="model">共评 DNC</option><option value="personal">个人 DNC</option></select> <main id="totals"></main></section>
<section><main><span>每类数量　<span style="color:#444856">■ 实际评价</span>　<b>■ DNC 首选</b>　<span style="color:#b7843f">■ 个人频次首选</span></span><small id="max"></small></main><div id="bars"></div></section>
<section><main><span>每周平均倒数排名　MRR ↑</span><small id="mean"></small></main><canvas id="trend" width="2100" height="225"></canvas></section>
<small>严格使用此前日期的历史。周度聚合不展示账户、信任边或个人评价记录。排名 1、2、3 的得分分别为 1、1/2、1/3。</small>
<script>const data=__TRACE__;
function draw(f,t){
 const method=el("method").value;
 f={...f,model:f[method]};
 el("date").textContent=f.begin+" — "+f.end+"　 · 　"+f.n+" 条评价";
 const pct=k=>(100*k/f.n).toFixed(1)+'%';
 el("totals").innerHTML='<b>首选命中 '+pct(f.model.top1)+'</b><span>前五命中 '+pct(f.model.top5)+'</span><span>DNC　'+f.model.mrr.toFixed(4)+'</span><span>频次　'+f.frequency.mrr.toFixed(4)+'</span>';
 const cap=Math.max(...f.actual,...f.model.first,...f.frequency.first);
 const colors=['#444856','#006c79','#b7843f'];
 el("max").textContent='本周满刻度 '+cap+' 条';
 el("bars").innerHTML=data.categories.map((label,k)=>{
 const vs=[f.actual[k],f.model.first[k],f.frequency.first[k]];
 return '<div class="group" title="'+label+'　'+vs.join(' / ')+'"><span class="columns">'+vs.map((v,i)=>'<i style="height:'+v*100/cap+'%;background:'+colors[i]+'"></i>').join('')+'</span><em>'+label+'</em></div>'}).join('');
 const context=el("trend").getContext("2d");context.clearRect(0,0,2100,225);
 let label=[];
 for(const [i,key] of [method,'frequency'].entries()){
  context.beginPath();context.lineWidth=4;context.strokeStyle=colors[i+1];
  let sum=0,n=0;
  frames.forEach((g,k)=>{const x=12+2076*k/(frames.length-1);
   if(k<=t){sum+=g.n*g[key].mrr;n+=g.n}
   context.lineTo(x,216-600*(g[key].mrr-.4))});context.stroke();
  label.push((sum/n).toFixed(5))}
 const x=12+2076*t/(frames.length-1);context.strokeStyle='#202d3b';context.beginPath();context.moveTo(x,8);context.lineTo(x,223);context.stroke();
 el("mean").textContent="截至本周累计　DNC "+label[0]+"　/　频次 "+label[1]
}
const el=id=>document.getElementById(id), s=el('time'), frames=data.frames;
s.max=frames.length-1;
let clock;
function show(){const t=+s.value;el('step').textContent=(t+1)+' / '+frames.length;draw(frames[t],t)}
function stop(){clearInterval(clock);clock=null;el('play').textContent='播放'}
el('play').onclick=()=>{if(clock)return stop();if(+s.value===frames.length-1){s.value=0;show()}el('play').textContent='暂停';
clock=setInterval(()=>{s.stepUp();show();if(+s.value===frames.length-1)stop()},480)};
el('next').onclick=()=>{stop();s.stepUp();show()};el('back').onclick=()=>{stop();s.stepDown();show()};
s.oninput=()=>{stop();show()};el('method').oninput=show;show();
</script></html>"""

if __name__ == "__main__":
    frames, details = record()
    write(
        Path(sys.argv[1]),
        "SIMS · DNC with gated peers and causal popularity",
        details["seed"],
        frames,
        PAGE,
        svg(frames),
        selected=details["step"],
        comparison=str(PERSONAL),
        comparison_sha256=digest(PERSONAL),
        categories=CATEGORIES,
        targets=sum(f["n"] for f in frames),
    )
