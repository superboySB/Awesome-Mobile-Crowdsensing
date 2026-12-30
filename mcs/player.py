"""SVG drawing primitives and an offline timeline for the task's measured states."""

import json
from html import escape
from pathlib import Path


def label(x, y, text, color, size=17, weight=500, anchor="start"):
    return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(text))}</text>'


def box(x, y, w, h, color, r=0):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{color}"/>'


def dot(point, r, color, attr=""):
    x, y = point
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" {attr}/>'


def route(points, color, width=2, attr=""):
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" {attr}/>'


def plot(values, bounds, maximum, color):
    x, y, w, h = bounds
    return route(
        [(x + w * i / (len(values) - 1), y + h * (1 - v / maximum)) for i, v in enumerate(values)],
        color,
        2.4,
    )


def project(size, x, y, w, h, north=True):
    scale = min(w / size[0], h / size[1])
    return lambda p: (
        x + w / 2 + (p[0] - size[0] / 2) * scale,
        y + h / 2 + (p[1] - size[1] / 2) * scale * (-1 if north else 1),
    )


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )


def draw(data, base, overlay, start, canvas, ink, accent, toggles):
    """The static GitHub view and interactive viewer render the same episode."""
    frames = data["frames"]

    def shell(overlay):
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 644" width="1160" height="644" font-family="Arial, sans-serif"><title>{escape(data["algorithm"])}</title>{box(0, 0, 1160, 644, canvas)}{base}<g id="moment">{overlay}</g></svg>'

    preview = shell(overlay(data, start))
    layers = encode([overlay(data, i) for i in range(len(frames))])
    checks = "".join(
        f'<label><input type="checkbox" data-layer="{name}" checked>{escape(title)}</label>'
        for name, title in toggles.items()
    )
    title = escape(data["algorithm"])
    page = f"""<!doctype html>
<html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
*{{box-sizing:border-box}}body{{margin:0 auto;padding:12px;max-width:1184px;background:{canvas};color:{ink};font:15px system-ui,sans-serif}}
svg{{width:100%;height:auto;display:block}}nav,footer{{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:10px 14px}}
button,select{{cursor:pointer;font:inherit;background:transparent;color:inherit;padding:6px 10px;border:1px solid {ink}75;border-radius:7px}}
button#play{{background:{ink};color:{canvas};min-width:72px}}input{{accent-color:{accent}}}input[type=range]{{flex:1;min-width:120px}}
label{{cursor:pointer}}output{{font:16px monospace}}footer{{font-size:12px;opacity:.8;overflow-wrap:anywhere}}option{{color:black;background:white}}
</style><main>{shell("")}
<nav><button id="play">播放</button><button id="back" aria-label="上一步">−1</button>
<input aria-label="时间轴" id="timeline" type="range" min="0" max="{len(frames) - 1}" value="{start}">
<button id="next" aria-label="下一步">+1</button><output id="at"></output><select aria-label="播放速度" id="speed">
<option value="2">2 fps</option><option value="6" selected>6 fps</option><option value="15">15 fps</option><option value="30">30 fps</option></select></nav>
<nav>{checks}<button id="save">导出原始轨迹</button></nav>
<footer>{title} · seed {data["seed"]} · SHA256 {data["sha256"]}</footer></main>
<script type="application/json" id="record">{encode(data)}</script><script>
"use strict";
const parts={layers};
const el=id=>document.getElementById(id), bar=el('timeline'), play=el('play');
let timer=0;
const css=document.head.appendChild(document.createElement('style'));
function update() {{
 el('moment').innerHTML=parts[bar.value];
 el('at').textContent=bar.value+' / '+bar.max;
}}
function stop(){{clearInterval(timer);timer=0;play.textContent='播放'}}
function run() {{
 if(bar.value===bar.max)bar.value=0;
 update();play.textContent='暂停';
 timer=setInterval(()=>{{bar.stepUp();update();if(bar.value===bar.max)stop()}},1000/+el('speed').value)
}}
play.onclick=()=>timer?stop():run();
bar.oninput=()=>{{stop();update()}};
el('next').onclick=()=>{{stop();bar.stepUp();update()}};
el('back').onclick=()=>{{stop();bar.stepDown();update()}};
el('speed').onchange=()=>{{if(timer){{stop();run()}}}};
document.querySelectorAll('[data-layer]').forEach(x=>x.onchange=()=>{{
 css.textContent=Array.from(document.querySelectorAll('[data-layer]:not(:checked)')).map(y=>'.'+y.dataset.layer+'{{display:none}}').join('');
}});
el('save').onclick=()=>{{
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([el('record').textContent],{{type:'application/json'}}));
 a.download='trace.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),4000);
}};
update()</script></html>"""
    return {"trace.json": encode(data), "preview.svg": preview, "replay.html": page}


def export(task, target):
    from .train import digest

    data = task.record()
    data.update(
        branch=task.BRANCH,
        algorithm=task.ALGORITHM,
        seed=task.SEED,
        checkpoint=task.CHECKPOINT,
        sha256=digest(task.CHECKPOINT),
    )
    task.audit(data)
    path = Path(target)
    path.mkdir(exist_ok=True, parents=True)
    for name, text in task.render(data).items():
        (path / name).write_text(text, encoding="utf8")
    print(task.BRANCH, len(data["frames"]), data["sha256"], data["metrics"])
