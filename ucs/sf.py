"""San Francisco inference, with explicitly separate normalized and metric views."""

from pathlib import Path

import numpy as np

from mcs.atlas import CREDIT, svg_image
from mcs.player import box, dot, encode, label, plot, route

from . import show
from .env import JOULES

BRANCH, ALGORITHM, STEPS, SEED = show.BRANCH, show.ALGORITHM, show.STEPS, show.SEED
CHECKPOINT = "release/deadline/sf/best.npz"
# datasets/Sanfrancisco/{old_env_config,env_config}.py and mcs.data._static.
# This second, independent window belongs to the legacy display, not the UCS model.
GEO = {
    "type": "normalized-reference",
    "bounds": [[-122.4620, 37.7441], [-122.3829, 37.8137]],
    "metres": [6951, 7734],
    "axis": ["east", "south"],
}
PAPER, INK, RED, MUTED = "#fbf8f1", "#1b2e35", "#c33626", "#546567"
FLEET = ["#006f62", "#215dac", "#9e4d00"]
HERO = 164


def record():
    return dict(show.sample("sf", CHECKPOINT), geo=GEO)


def audit(data):
    show.audit(data)
    if (
        data["city"] != "San Francisco"
        or data["geo"] != GEO
        or len(data["nodes"]) != 251
    ):
        raise ValueError("Wrong SF display frame")
    size = data["extent"]
    np.testing.assert_allclose(size, [6680, 4491], atol=0.001)
    points = np.load("datasets/Sanfrancisco/poi_location.npy", allow_pickle=False)
    np.testing.assert_allclose(data["nodes"], points * size, atol=0.006)
    for f in data["frames"]:
        if any(
            i not in range(3) or b not in range(251) or n <= 0 for i, b, n in f["links"]
        ):
            raise ValueError("Invalid transfer")
        if f["seconds"] != f["step"] * 20:
            raise ValueError("Broken slot clock")


def bounds(data, local):
    width = 535
    east, span = data["extent"] if local else GEO["metres"]
    height = width * span / east
    return (18, 322 - height / 2, width, height)


def coords(data, local):
    """Keep simulation metres intact. Only the legacy display has y increasing south."""
    x, y, width, height = bounds(data, local)
    sx, sy = data["extent"]

    def project(p):
        v = p[1] / sy
        return x + width * p[0] / sx, y + height * (1 - v if local else v)

    return project


def stationary(data, local):
    xy = coords(data, local)
    base = '<g class="zones">'
    for zone in data["zones"]:
        base += route(
            [xy(p) for p in zone + [zone[0]]],
            "#713255",
            1.25,
            'style="fill:#8f4e70;fill-opacity:.32"',
        )
    base += '</g><g class="sites">'
    base += "".join(
        dot(xy(p), 2.65, "#29455d", 'stroke="white" stroke-width=".7"')
        for p in data["nodes"]
    )
    return base + "</g>"


def rotor(point, color, number):
    x, y = point
    return (
        f'<g transform="translate({x:.2f} {y:.2f})"><title>无人机 {number}</title>'
        '<path d="M-6 -6L6 6M-6 6L6 -6" stroke="white" stroke-width="5"/>'
        + "".join(
            dot((u, v), 3.6, color, 'stroke="white"') for u in (-6, 6) for v in (-6, 6)
        )
        + dot((0, 0), 6.6, color, 'stroke="white"')
        + label(0, 3.5, number, "white", 10, 800, "middle")
        + "</g>"
    )


def markers(data, i, local):
    xy = coords(data, local)
    frames = data["frames"]
    f = frames[i]
    layer = (
        '<g class="late">'
        + "".join(
            dot(xy(data["nodes"][j]), 4.7, RED, 'stroke="white"') for j in f["overdue"]
        )
        + "</g>"
    )
    for k, color in enumerate(FLEET):
        layer += route(
            [xy(t["points"][k]) for t in frames[max(0, i - 32) : i + 1]],
            color,
            2.6,
            'class="paths"',
        )
    for a, b, n in f["links"]:
        loc, dst = xy(f["points"][a]), xy(data["nodes"][b])
        layer += (
            f'<g class="links"><title>无人机 {a + 1} · 队列 {b} · {n} 包</title>'
            + route([loc, dst], FLEET[a], 1.6, 'stroke-dasharray="3 2"')
            + dot(dst, 4, FLEET[a], 'stroke="white"')
            + "</g>"
        )
    return layer + "".join(
        rotor(xy(f["points"][k]), c, k + 1) for k, c in enumerate(FLEET)
    )


def dashboard(data):
    frames, m = data["frames"], data["metrics"]
    base = label(585, 45, "旧金山   /   机群服务时限", INK, 27, 800)
    base += label(1134, 44, "GTrXL   ·   IMPALA", MUTED, 15, 700, "end")
    base += label(
        585,
        75,
        "251 个固定队列    /    3 架无人机    /    每步 20 秒    /    超时阈值 2,000 秒",
        MUTED,
        15,
        600,
    )
    base += box(580, 96, 558, 112, INK, 12)
    for x, title, c in [
        (603, "经过时间", "white"),
        (784, "超时队列", "#ffb8a6"),
        (950, "本步收包", "white"),
    ]:
        base += label(x, 128, title, c, 16, 650)
    base += label(585, 296, "累计收包", FLEET[0], 20, 700) + label(
        687, 296, "/  到达", MUTED, 17, 700
    )
    for key, c in [("arrived", "#959692"), ("packets", FLEET[0])]:
        base += plot(
            [f[key] for f in frames], (589, 310, 540, 78), frames[-1]["arrived"], c
        )
    late = [len(f["overdue"]) for f in frames]
    base += label(585, 433, "超时队列数", RED, 20, 700) + label(
        1130, 433, f"峰值  {max(late)}", MUTED, 16, 650, "end"
    )
    base += plot(late, (589, 449, 540, 57), max(late) or 1, RED)
    base += label(
        585,
        543,
        "●  队列    /    红点  超时    /    紫色区  仿真禁飞区    /    虚线  已收包",
        INK,
        15,
        600,
    )
    base += box(580, 565, 558, 58, "#e8ece7", 9)
    base += label(598, 601, f"本局加权 AoI-bar  {m['weighted_bar']:.2f}", INK, 19, 700)
    base += label(
        1118, 601, f"本局收包率  {100 * m['collect']:.2f}%", FLEET[0], 19, 700, "end"
    )
    return base


def panel(data, i):
    f = data["frames"][i]
    minutes, seconds = divmod(f["seconds"], 60)
    out = label(602, 183, f"{minutes:02d}:{seconds:02d}", "white", 40, 750)
    out += label(783, 183, len(f["overdue"]), "#ffb8a6", 40, 750)
    out += label(949, 183, sum(n for _, _, n in f["links"]), "white", 40, 750)
    for k, c in enumerate(FLEET):
        out += label(
            585 + 187 * k,
            246,
            f"机 {k + 1}   电量 {f['energy'][k] / JOULES:.1%}",
            c,
            16,
            700,
        )
    out += label(
        1130, 296, f"{f['packets']:,}  /  {f['arrived']:,} 包", INK, 17, 650, "end"
    )
    x = 589 + i / STEPS * 540
    return out + box(x, 309, 1.5, 83, INK) + box(x, 448, 1.5, 61, INK)


def render(data):
    geo, local = bounds(data, False), bounds(data, True)
    x, y, w, h = geo
    fixed = [stationary(data, mode) for mode in [False, True]]
    parts = [
        (markers(data, i, False), markers(data, i, True), panel(data, i))
        for i in range(STEPS + 1)
    ]
    image = svg_image("sf", GEO["bounds"], *geo)
    scene = (
        '<svg id="scene" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 644" width="1160" height="644" font-family="Arial,sans-serif">'
        "<title>旧金山 UCS · 归一化地理参照与局部仿真坐标</title>"
        + box(0, 0, 1160, 644, PAPER)
        + dashboard(data)
        + f'<clipPath id="field"><rect id="clip" x="{x}" y="{y}" width="{w}" height="{h}" rx="10"/></clipPath>'
        + '<g id="surface" clip-path="url(#field)">'
        + box(*geo, "#e1e9e7")
        + '<g id="camera"><g class="basemap">'
        + image
        + "</g>"
        + f'<g id="fixed">{fixed[0]}</g><g id="markers">{parts[HERO][0]}</g></g></g>'
        + '<g id="reference">'
        + box(24, 30, 300, 30, INK, 7)
        + label(36, 51, "归一化地理参照  ·  非实测 GPS", "white", 15, 700)
        + box(517, 33, 26, 44, "white", 6)
        + label(530, 49, "N", INK, 13, 800, "middle")
        + '<path d="M530 52l-6 18 6 -4 6 4Z" fill="#142439"/>'
        + box(145, 590, 401, 24, "white", 5)
        + label(346, 606, CREDIT, INK, 11, 600, "middle")
        + "</g>"
        + '<g id="metric" display="none">'
        + label(21, 68, "UCS 局部仿真坐标", INK, 23, 750)
        + label(
            21, 102, "6,680 × 4,491 米   ·   原点在左下   ·   等比例", MUTED, 16, 600
        )
        + label(
            21,
            548,
            "X 向右、Y 向上。地图参照模式采用旧版屏幕坐标，Y 向下。",
            MUTED,
            15,
            600,
        )
        + "</g>"
        + box(24, 574, 115, 40, "white", 5)
        + '<g transform="translate(35 597)" fill="#193041"><text id="distance" y="-4" font-size="12" font-weight="700">底图 1 km</text>'
        + f'<path id="scale" d="M0 0v5h{w / GEO["metres"][0] * 1000:.3f}v-5" fill="none" stroke="#193041" stroke-width="2"/></g>'
        + f'<g id="panel">{parts[HERO][2]}</g></svg>'
    )
    checks = "".join(
        f'<label><input type="checkbox" data-layer="{name}" checked>{title}</label>'
        for name, title in [
            ("basemap", "底图"),
            ("zones", "禁飞区"),
            ("sites", "队列"),
            ("paths", "航迹"),
            ("links", "成功传输"),
            ("late", "超时队列"),
        ]
    )
    script = Path(__file__).with_name("sf.js").read_text()
    page = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>旧金山 · 三机 FIFO 采集与时限控制</title><style>
*{{box-sizing:border-box}}body{{margin:auto;padding:8px 12px;max-width:1184px;background:{PAPER};color:{INK};font:15px system-ui,sans-serif}}
#scene{{width:100%;height:auto;display:block;user-select:none}}#surface{{cursor:grab;touch-action:none}}#surface:active{{cursor:grabbing}}
nav,footer{{display:flex;align-items:center;gap:11px;flex-wrap:wrap;margin:10px 18px}}
button,select{{cursor:pointer;font:inherit;background:transparent;color:inherit;padding:6px 10px;border:1px solid #1b2e3560;border-radius:7px}}
button:hover,button:focus-visible{{outline:2px solid #006f62}}button#play{{background:{INK};color:{PAPER};min-width:70px}}
input{{accent-color:#006f62}}input[type=range]{{flex:1;min-width:110px}}label{{cursor:pointer;white-space:nowrap}}
output{{font:14px ui-monospace,monospace}}footer{{font-size:12px;overflow-wrap:anywhere}}
a{{color:inherit}}#save{{margin-left:auto}}#hint{{font-size:13px}}
</style><main>{scene}
<nav><button id="play">播放</button><button id="back" aria-label="上一步">−1</button>
<input aria-label="时间轴" id="timeline" type="range" min="0" max="{STEPS}" value="{HERO}">
<button id="next" aria-label="下一步">+1</button><output id="at"></output><select aria-label="播放速度" id="speed">
<option value="2">2 帧/秒</option><option value="6" selected>6 帧/秒</option><option value="15">15 帧/秒</option><option value="30">30 帧/秒</option></select></nav>
<nav><select id="projection" aria-label="坐标系"><option>旧金山归一化地理参照</option><option>UCS 局部等比坐标</option></select>{checks}<button id="save">导出记录</button></nav>
<nav><button id="out" aria-label="缩小">−</button><output id="zoom"></output><button id="in" aria-label="放大">＋</button><button id="reset">复位</button>
<span id="hint">滚轮缩放 · 拖动平移</span><output id="coord"></output></nav>
<footer><a href="https://www.openstreetmap.org/copyright">© OpenStreetMap contributors</a> · {ALGORITHM} · seed {SEED} · SHA256 {data["sha256"]}</footer>
</main><script type="application/json" id="record">{encode(data)}</script><script>
"use strict";
const parts={encode(parts)}, rects={encode([geo, local])}, fixed={encode(fixed)};
{script}
</script></html>"""
    return {"trace.json": encode(data), "preview.svg": scene, "replay.html": page}
