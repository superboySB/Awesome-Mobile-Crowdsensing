"""Episode zero of the matched social-incentive games, with a round-level audit."""

import json
import sys
from pathlib import Path

import jax
import numpy as np

from mcs.episode import paired_keys
from mcs.verify import MODEL, write

from . import ppo
from .game import Game, Scenario
from .report import _restore

SEED = 350471


def record(game, path):
    cfg = json.loads((path.parent / "config.json").read_text())["training"]
    initial = ppo.initialize(cfg["seed"], game.c.users, cfg.get("pacing", 0))
    actor, meta = _restore(path.parent, initial)
    key = paired_keys(SEED, 1)[0]
    streams = {}
    for label, method in [("paced", "sample"), ("reply", "reply")]:
        tasks, state, reward, stats = jax.device_get(ppo.rollout(game, actor, key, method))
        streams[label] = [
            {
                "energy": state.energy[i].tolist(),
                "effort": state.previous[i].tolist(),
                "reward": reward[i].tolist(),
                "server": float(stats["server"][i]),
            }
            for i in range(game.c.rounds)
        ]
    return (
        [
            {"round": i + 1, "task": int(k), "paced": streams["paced"][i], "reply": streams["reply"][i]}
            for i, k in enumerate(tasks)
        ],
        meta,
        cfg,
    )


def validate(data):
    game = Game()
    expected = game.draw(paired_keys(data["seed"], 1)[0])[0]
    np.testing.assert_array_equal([f["task"] for f in data["frames"]], expected)
    for method in ("paced", "reply"):
        charge = np.full(10, 50.0)
        for t, f in enumerate(data["frames"]):
            assert f["round"] == t + 1
            row = f[method]
            x = np.array(row["effort"])
            total = x.sum()
            k = f["task"]
            payout = float(game.budget[k]) * x / max(0.001, total)
            spent = x * np.asarray(game.cost)
            charge = np.where(charge - spent < 1e-4, 0, charge - spent)
            np.testing.assert_allclose(row["energy"], charge, atol=1e-4)
            np.testing.assert_allclose(
                row["reward"], payout - spent + x * (np.asarray(game.graph) @ x), atol=1e-5
            )
            np.testing.assert_allclose(
                row["server"], float(game.quality[k]) * total - float(game.budget[k]), atol=2e-5
            )


def preview(frames):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 515" font-family="sans-serif" fill="#153d3e"><rect width="1120" height="515" fill="#f6f8ef"/>',
        '<text x="42" y="42" font-size="17" fill="#237263">DRL-SIM  /  EPISODE 0     ·     VEHICLE EFFORT</text>',
        '<text x="42" y="80" font-size="27" font-weight="bold">How ten vehicles spend one battery over 64 rounds</text>',
    ]
    for n, (name, label, color) in enumerate(
        [("paced", "Time-aware IPPO", "#027f68"), ("reply", "Myopic best reply", "#c6672c")]
    ):
        y = 123 + 178 * n
        payoff = np.mean([f[name]["server"] for f in frames])
        completed = np.mean([sum(f[name]["effort"]) > 0.001 for f in frames])
        out.append(
            f'<text x="42" y="{y}" font-size="19" fill="{color}">{label}</text><text x="1056" y="{y}" text-anchor="end" font-size="17">Completion {completed:.1%}     ·     Server {payoff:.2f} / round</text>'
        )
        for i in range(10):
            out.append(f'<text x="53" y="{y + 25 + 13 * i}" font-size="11">V{i + 1}</text>')
            for t, f in enumerate(frames):
                x = f[name]["effort"][i]
                out.append(
                    f'<rect x="{80 + 15.25 * t}" y="{y + 15 + 13 * i}" width="14" height="11" rx="1.5" fill="{color}" opacity="{0.07 + 0.93 * x**0.5:.3f}"/>'
                )
    for t in (1, 8, 16, 24, 32, 40, 48, 56, 64):
        out.append(
            f'<text x="{87 + 15.25 * (t - 1)}" y="467" text-anchor="middle" font-size="14">{t}</text>'
        )
    return (
        "".join(out)
        + '<text x="42" y="497" font-size="14">Each column is one identical task draw. Darker tiles indicate more effort. Pale tiles indicate no contribution.</text></svg>'
    )


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>DRL-SIM · 社交激励</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{--accent:#007864;max-width:1120px;margin:22px auto;padding:0 16px;background:#f4f7ef;color:#143638;font:15px system-ui;font-variant-numeric:tabular-nums}
h1{margin:8px 0;font-size:28px}small{color:#46696a}header{display:flex;justify-content:space-between;align-items:center}
section{background:white;border-radius:12px;padding:14px;margin-top:12px;overflow:auto}canvas{width:100%;display:block}
table{width:100%;border-collapse:collapse;text-align:right;min-width:670px}td,th{padding:5px 12px;border-bottom:1px solid #ecf1ee}th{font-size:14px;color:#557069}meter{width:78px;accent-color:#007864}#task{font-size:17px;font-weight:600}nav{display:flex;gap:12px;align-items:center;margin:18px 0;flex-wrap:wrap}button,select{font:inherit;border:1px solid var(--accent);border-radius:8px;background:none;color:inherit;line-height:30px;cursor:pointer;padding:0 12px}#play{color:white;background:var(--accent);min-width:80px}input{flex:1;min-width:60px;accent-color:var(--accent)}output{min-width:80px;text-align:center;font-variant-numeric:tabular-nums}</style>
<header><div><small>DRL-SIM　 / 　TEST 0000　 · 　64 ROUNDS</small><h1>一块电池，十辆车如何分配贡献？</h1></div>
<select id="policy"><option value="paced">时间感知 IPPO</option><option value="reply">单轮最佳应对</option></select></header>
<nav><button id="play">播放</button><button id="back" aria-label="上一步">−</button><input type="range" id="time" aria-label="时间" min="0" value="0" step="1"><button id="next" aria-label="下一步">+</button><output id="step"></output></nav><section><span id="task"></span><canvas width="2140" height="340" id="grid"></canvas>
<small>纵轴为车辆，横轴为任务轮次。颜色越深贡献越多，橙框标记当前轮。切换方法时保持同一任务序列。</small></section>
<section><table><thead><tr><th>车辆</th><th>贡献</th><th>分账</th><th>耗电</th><th>社交收益</th><th>个人效用</th><th>轮末电量</th></tr></thead><tbody id="rows"></tbody></table></section>
<script>const data=__TRACE__;
function draw(f,t){
 const method=el("policy").value,row=f[method],budget=data.budget[f.task],x=row.effort,total=x.reduce((a,b)=>a+b,0),fmt=n=>n.toFixed(3);
 el('task').textContent='任务 '+(f.task+1)+'　 · 　预算 '+budget+'　 · 　质量系数 '+data.quality[f.task]+'　 · 　总贡献 '+fmt(total)+'　 · 　发布方效用 '+fmt(row.server);
 el('rows').innerHTML=x.map((v,i)=>{
 const social=v*data.graph[i].reduce((a,b,j)=>a+b*x[j],0);
 return '<tr><td>V'+(i+1)+'</td>'+[v,total>.001?budget*v/total:0,v*data.cost[i],social,row.reward[i]].map(k=>'<td>'+fmt(k)+'</td>').join('')+'<td><meter min="0" max="50" value="'+row.energy[i]+'"></meter>　'+row.energy[i].toFixed(1)+'</td></tr>'}).join('');
 const ctx=el('grid').getContext('2d');ctx.clearRect(0,0,2140,340);ctx.font='22px system-ui';
 frames.forEach((r,i)=>{const h=66+32*i;
  ctx.fillStyle='#4e7172';if((i+1)%8===0||i===0)ctx.fillText(i+1,h,328);
  r[method].effort.forEach((v,j)=>{if(i===0){ctx.fillStyle='#4e7172';ctx.fillText('V'+(j+1),5,39+28*j)}
  ctx.fillStyle='rgba(0,119,97,'+(.08+.92*Math.sqrt(v))+')';ctx.fillRect(h,20+28*j,29,24)})
 });ctx.strokeStyle='#d77529';ctx.lineWidth=4;ctx.strokeRect(64+t*32,15,33,285)
}
const el=id=>document.getElementById(id), s=el('time'), frames=data.frames;
s.max=frames.length-1;
let clock;
function show(){const t=+s.value;el('step').textContent=(t+1)+' / '+frames.length;draw(frames[t],t)}
function stop(){clearInterval(clock);clock=null;el('play').textContent='播放'}
el('play').onclick=()=>{if(clock)return stop();if(+s.value===frames.length-1){s.value=0;show()}el('play').textContent='暂停';
clock=setInterval(()=>{s.stepUp();show();if(+s.value===frames.length-1)stop()},480)};
el('next').onclick=()=>{stop();s.stepUp();show()};el('back').onclick=()=>{stop();s.stepDown();show()};
s.oninput=()=>{stop();show()};show();el('policy').oninput=show;
</script></html>"""


def main(path):
    game = Game(Scenario())
    frames, meta, cfg = record(game, MODEL)
    write(
        path,
        "DRL-SIM · paced Q-critic IPPO",
        SEED,
        frames,
        PAGE,
        preview(frames),
        graph=game.graph.tolist(),
        cost=game.cost.tolist(),
        quality=game.quality.tolist(),
        budget=game.budget.tolist(),
        selected=meta["step"],
        training_seed=cfg["seed"],
        trial=0,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
