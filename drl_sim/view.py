"""Offline aggregate chart and a time scrubber for the first paired game."""

import csv
import html
import json

import numpy as np

_PALETTE = {"ippo": "#007762", "minimum": "#7057a8", "reply": "#c05417", "random": "#416693"}
_LABELS = {"ippo": "IPPO", "minimum": "Minimum", "reply": "Best reply", "random": "Random"}


def _chart(history, meta, energy):
    with history.open() as f:
        validation = list(csv.DictReader(f))
    curve = np.array([float(v["vehicle"]) for v in validation])
    steps = np.array([int(v["step"]) for v in validation])
    extent = max(1, steps[-1])
    best = meta["models"]["ippo"]["step"]
    config = meta["scenario"]
    count = meta["count"]
    rounds = config["rounds"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="552" viewBox="0 0 1080 552">',
        "<title>Validation and battery use in the social sensing game</title>",
        '<rect width="1080" height="552" fill="#f6f7f2"/>',
        '<g font-family="Arial,sans-serif" fill="#142934">',
    ]

    def label(x, y, text, size=15, color="#142934", weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{html.escape(str(text))}</text>'
        )

    def path(xs, ys, color):
        pairs = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(xs, ys, strict=True))
        svg.append(
            f'<polyline points="{pairs}" fill="none" stroke="{color}" stroke-width="3" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )

    label(40, 39, "DRL-SIM   /   SOCIAL INCENTIVES", 14, "#007762", 700)
    label(40, 77, "How long can vehicles sustain contributions?", 30, weight=700)
    label(
        1040,
        74,
        f"{config['users']} vehicles   ·   {rounds} rounds   ·   {count:,} paired games",
        16,
        anchor="end",
    )
    for x in [40, 548]:
        svg.append(f'<rect x="{x}" y="104" width="492" height="290" rx="8" fill="white"/>')
    label(60, 138, "Validation reward per vehicle and round", 18, weight=700)
    label(568, 138, "Mean energy remaining on test games", 18, weight=700)
    bottom = 322
    for x, ticks, cols, name in [
        (104, np.linspace(min(0.0, curve.min()), max(0.1, curve.max()), 5), extent, "Updates"),
        (608, np.linspace(0, 50, 5), rounds, "Round"),
    ]:
        for i, val in enumerate(ticks):
            y = bottom - i * 37
            label(x - 10, y + 5, f"{val:.2f}" if x == 104 else f"{val:g}", 13, "#536774", anchor="end")
            path([x, x + 397], [y, y], "#eff3f3")
        for val in np.unique(np.linspace(0, cols, 5, dtype=int)):
            label(x + round(val / cols * 397), bottom + 22, val, 13, "#536774", anchor="middle")
        label(x + 195, 375, name, 14, "#536774", anchor="middle")
    xs = 104 + 397 * steps / extent
    ys = bottom - 148 * (curve - min(0, curve.min())) / (max(0.1, curve.max()) - min(0, curve.min()))
    path(xs, ys, _PALETTE["ippo"])
    index = int(np.flatnonzero(steps == best)[0])
    svg.append(
        f'<circle cx="{xs[index]}" cy="{ys[index]}" r="6" stroke="white" stroke-width="2" fill="#007762"/>'
    )
    for name, color in reversed(list(_PALETTE.items())):
        path(np.linspace(608, 1005, rounds + 1), bottom - 148 * energy[name] / 50, color)
    for col, (name, color) in enumerate(_PALETTE.items()):
        score = meta["methods"][name]
        x = 48 + 251 * col
        path([x, x + 25], [432, 432], color)
        label(x + 36, 438, _LABELS[name], 17, color, 700)
        label(x, 474, f"{score['completion']:.2%}", 28, weight=700)
        label(x, 496, f"Vehicle {score['vehicle']:+.3f}   /   Server {score['server']:.2f}", 14)
    label(
        48,
        530,
        f"Completion rates and payoffs per round   ·   Selected on validation at update {best}",
        14,
        "#536774",
    )
    return "".join(svg) + "</g></svg>"


def render(out, history, meta, energy, traces, game):
    chart = _chart(history, meta, energy)
    (out / "results.svg").write_text(chart)
    payload = {
        "traces": traces,
        "cost": game.cost.tolist(),
        "graph": game.graph.tolist(),
        "budget": game.budget.tolist(),
        "quality": game.quality.tolist(),
    }
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    (out / "replay.html").write_text(_PAGE.replace("@@CHART@@", chart).replace("@@DATA@@", data))


_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DRL-SIM · Matched game 0</title>
<style>
body{max-width:1080px;margin:auto;color:#142934;background:#f6f7f2;font:16px/1.5 system-ui,sans-serif}
svg{width:100%;height:auto}main{padding:4%;background:white;margin:0 4% 4%;border-radius:10px}
header{display:flex;align-items:center;flex-wrap:wrap;gap:12px} select,input,button{font:inherit}
input{flex:1;accent-color:#007762}button{background:#007762;color:white;border:0;border-radius:5px;padding:6px 16px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:8px 12px;border-bottom:1px solid #e7efec;text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}small{color:#536774}meter{accent-color:#007762}
</style>@@CHART@@
<main><h2>Game 0 · Contributions by vehicle</h2>
<header><label>Policy <select id="method"></select></label><button id="play">Play</button>
<input aria-label="Round" type="range" id="round" min="1" value="1"><output id="number"></output></header>
<p id="task"></p><div style="overflow:auto"><table>
<thead><tr><th>Vehicle</th><th>Effort</th><th>Payment</th><th>Spent</th><th>Social</th><th>Reward</th><th>Battery</th></tr>
</thead><tbody id="rows"></tbody></table></div>
<p><small>All policies face the same task sequence. Battery values are measured after each round.
Social reward depends on simultaneous effort, including any diagonal weights.</small></p></main>
<script>
const data=@@DATA@@;
const get=id=>document.getElementById(id), choice=get("method"), slider=get("round"), button=get("play");
for(const name of Object.keys(data.traces)) choice.add(new Option(name,name));
choice.value="ippo";slider.max=data.traces.ippo.task.length;
const fmt=n=>n.toFixed(3);
function draw(){
 const s=data.traces[choice.value], t=Number(slider.value)-1, k=s.task[t], R=data.budget[k], x=s.effort[t];
 const total=x.reduce((a,b)=>a+b,0);
 get("number").value=(t+1)+" / "+slider.max;
 get("task").textContent="Task "+(k+1)+"   ·   Budget "+R+"   ·   Quality "+data.quality[k]+
    "   ·   Effort "+fmt(total)+"   ·   Server payoff "+fmt(s.server[t]);
 get("rows").innerHTML=x.map((v,i)=>{
  const battery=s.energy[t][i], paid=total>.001?R*v/total:0;
  const social=total>.001?v*data.graph[i].reduce((a,b,j)=>a+b*x[j],0):0;
  const values=[v,paid,total>.001?v*data.cost[i]:0,social,s.reward[t][i]];
  return '<tr><td>V'+(i+1)+'</td>'+values.map(n=>'<td>'+fmt(n)+'</td>').join("")+
   '<td><meter min="0" max="50" value="'+battery+'"></meter> '+battery.toFixed(1)+'</td></tr>';
 }).join("");
}
let timer;
function pause(){clearInterval(timer);timer=null;button.textContent="Play"}
button.onclick=()=>{
 if(timer){pause();return}
 if(slider.value===slider.max)slider.value=1;
 draw();button.textContent="Pause";
 timer=setInterval(()=>{slider.stepUp();draw();if(slider.value===slider.max)pause()},450);
};
choice.onchange=slider.oninput=draw;draw()
</script></html>"""
