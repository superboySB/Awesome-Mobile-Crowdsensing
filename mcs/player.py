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
        [
            (x + w * i / (len(values) - 1), y + h * (1 - v / maximum))
            for i, v in enumerate(values)
        ],
        color,
        2.4,
    )


def project(data, rect):
    """Project native east/north coordinates onto a north-up geographic viewport."""
    x, y, w, h = rect
    sx, sy = data["extent"]
    return lambda p: (x + w * p[0] / sx, y + h * (1 - p[1] / sy))


def viewport(data, x, y, width):
    east, north = data["geo"]["metres"]
    return (x, y, width, width * north / east)


def aircraft(point, color, number):
    """Readable rotor silhouette with the same centre as the simulation point."""
    x, y = point
    return (
        f'<g transform="translate({x:.2f} {y:.2f})"><title>无人机 {number}</title>'
        f'<g fill="{color}" stroke="#162a3a" stroke-width="1.1">'
        '<path d="M-6 -6L6 6M-6 6L6 -6" stroke-width="4"/>'
        + "".join(dot((u, v), 3.5, color) for u in (-6, 6) for v in (-6, 6))
        + '</g><circle r="5.7" fill="#142439" stroke="white" stroke-width=".8"/>'
        + label(0, 3.25, number, "white", 9, 800, "middle")
        + "</g>"
    )


def encode(value):
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")


def draw(data, base, overlay, start, canvas, ink, accent, toggles, rect, fixed=""):
    """One static base map and one moving SVG layer share a camera at every step."""
    from .atlas import svg_image

    x, y, width, height = rect
    geo = data["geo"]
    city = data["city"].lower()
    bounds = geo["bounds"]
    image = svg_image(city, bounds, x, y, width, height)
    scale = width / geo["metres"][0]
    metres = 500 if geo["metres"][0] > 2500 else 250
    sx, sy = x + 18, y + height - 20
    cx, cy = x + width - 21, y + 23
    title = escape(data["algorithm"])

    def shell(moving, panel):
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" id="scene" viewBox="0 0 1160 644" width="1160" height="644" font-family="Arial, sans-serif">'
            + f"<title>{title}</title>"
            + box(0, 0, 1160, 644, canvas)
            + base
            + f'<clipPath id="field"><rect x="{x}" y="{y}" width="{width}" height="{height}" rx="12"/></clipPath>'
            + '<g id="surface" clip-path="url(#field)">'
            + box(*rect, "#cfdfdf")
            + '<g id="camera"><g class="basemap">'
            + image
            + "</g>"
            + fixed
            + f'<g id="markers">{moving}</g></g></g>'
            + box(cx - 13, cy - 16, 26, 41, "#fcffff", 7)
            + label(cx, cy - 2, "N", "#163340", 13, 800, "middle")
            + f'<path d="M{cx} {cy}l-6 18 6 -4 6 4Z" fill="#163340"/>'
            + box(sx - 11, sy - 22, 136, 36, "#fcffff", 6)
            + f'<g transform="translate({sx} {sy})" fill="#163340"><text id="distance" y="-6" font-size="13" font-weight="700">{metres} m</text>'
            + f'<path id="scale" d="M0 0v5h{scale * metres:.3f}v-5" fill="none" stroke="#163340" stroke-width="2"/></g>'
            + box(x + width - 442, sy - 9, 436, 23, "#fcffff", 5)
            + label(
                x + width - 224,
                sy + 7,
                "OpenFreeMap · © OpenMapTiles · © OpenStreetMap contributors",
                "#163340",
                12,
                600,
                "middle",
            )
            + f'<g id="panel">{panel}</g></svg>'
        )

    parts = [overlay(data, i) for i in range(len(data["frames"]))]
    preview = shell(*parts[start])
    checks = "".join(
        f'<label><input type="checkbox" data-layer="{name}" checked>{escape(label_text)}</label>'
        for name, label_text in {"basemap": "底图", **toggles}.items()
    )
    script = Path(__file__).with_name("campus.js").read_text(encoding="utf8")
    page = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
*{{box-sizing:border-box}}body{{margin:auto;padding:8px 12px;max-width:1184px;background:{canvas};color:{ink};font:15px system-ui,sans-serif}}
#scene{{width:100%;height:auto;display:block;user-select:none}}#surface{{cursor:grab;touch-action:none}}#surface:active{{cursor:grabbing}}
nav,footer{{display:flex;align-items:center;gap:11px;flex-wrap:wrap;margin:10px 18px}}
button,select{{cursor:pointer;font:inherit;background:transparent;color:inherit;padding:6px 10px;border:1px solid {ink}60;border-radius:7px}}
button:hover,button:focus-visible{{outline:2px solid {accent}}}
button#play{{background:{ink};color:{canvas};min-width:70px}}input{{accent-color:{accent}}}input[type=range]{{flex:1;min-width:110px}}
label{{cursor:pointer;white-space:nowrap}}output{{font:14px ui-monospace,monospace;font-variant-numeric:tabular-nums}}footer{{font-size:12px;opacity:.87;overflow-wrap:anywhere}}
a{{color:inherit}}option{{color:black;background:white}}#save{{margin-left:auto}}#hint{{font-size:13px}}
</style><main>{shell("", "")}
<nav><button id="play">播放</button><button id="back" aria-label="上一步">−1</button>
<input aria-label="时间轴" id="timeline" type="range" min="0" max="{len(parts) - 1}" value="{start}">
<button id="next" aria-label="下一步">+1</button><output id="at"></output><select aria-label="播放速度" id="speed">
<option value="2">2 帧/秒</option><option value="6" selected>6 帧/秒</option><option value="15">15 帧/秒</option><option value="30">30 帧/秒</option></select></nav>
<nav>{checks}<button id="save">导出记录</button></nav>
<nav><button id="out" aria-label="缩小">−</button><output id="zoom"></output><button id="in" aria-label="放大">＋</button><button id="reset">复位</button>
<span id="hint">滚轮缩放 · 拖动平移</span><output id="coord"></output></nav>
<footer><a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">© OpenStreetMap contributors</a> · {title} · seed {data["seed"]} · SHA256 {data["sha256"]}</footer>
</main><script type="application/json" id="record">{encode(data)}</script><script>
"use strict";
const parts={encode(parts)}, rect={encode(rect)};
{script}
</script></html>"""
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
