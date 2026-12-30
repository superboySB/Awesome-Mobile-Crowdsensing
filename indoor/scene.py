"""One geometric scene for the offline player, evaluation runs and README."""

import json
from pathlib import Path

import numpy as np

from .data import BRIDGES, SHAFTS
from .env import A, P, T
from .layout import plates

COLORS = ("#105ad5", "#bb2d63", "#7c41b8", "#d04b0a", "#007795")
INK, MUTED, TEAL = "#112e42", "#4b6b7b", "#05675f"
WINDOW = "50 169 800 716"


def timeline(start, samples):
    frames = [{"step": i, "period": 1 + int(i > P)} for i in range(T + 1)]
    for name, (nodes, actions, sites, taken) in samples.items():
        frames[0][name] = {"node": [int(start)] * A, "actions": [], "take": [], "collected": 0, "rides": 0}
        for t in range(T):
            events = [
                [int(a), int(sites[t, a, k]), int(taken[t, a, k])] for a, k in np.argwhere(taken[t] > 0)
            ]
            frames[t + 1][name] = {
                "node": nodes[t].tolist(),
                "actions": actions[t].tolist(),
                "take": events,
                "collected": frames[t][name]["collected"] + int(taken[t].sum()),
                "rides": frames[t][name]["rides"] + int(np.isin(actions[t], [25, 26]).sum()),
            }
    return frames


def geometry(w, demand):
    return {
        "nodes": w.nodes.tolist(),
        "poi": w.poi.tolist(),
        "demand": demand,
        "bridges": BRIDGES,
        "lifts": SHAFTS.tolist(),
        "T": T,
        "P": P,
        "layout": plates(),
    }


def label(x, y, text, size, color=INK, weight=600, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
        f'text-anchor="{anchor}">{text}</text>'
    )


def point(x, y, r, color, stroke="white", width=1):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="{stroke}" stroke-width="{width}"/>'


def base(data, level):
    plate = data["layout"]["plates"][level]
    polygons = "".join(
        "M" + " ".join(f"{x},{y}" for x, y in polygon) + "Z" for polygon in plate["outlines"]
    )
    nodes = [(x, y) for z, y, x in data["nodes"] if z == level]
    # Undirected strokes for reciprocal planar moves only. Lifts and gap crossings
    # are drawn separately. No collision or corridor constraint is added.
    network = "".join(
        f"M{x},{y}l{u - x},{v - y}"
        for k, (x, y) in enumerate(nodes)
        for u, v in nodes[k + 1 :]
        if abs(u - x) <= 20 and abs(v - y) <= 20
    )
    mesh = "".join(f"M{x} {y}h.01" for x, y in nodes)
    gaps = "".join(f"M{x} {y}L{u} {v}" for (y, x), (v, u) in data["bridges"])
    return (
        f'<path class="plate" d="{polygons}" fill="#d9e7ec" fill-rule="evenodd" '
        'stroke="#91acbb" stroke-width="1.6" stroke-linejoin="round"/>'
        f'<g class="mesh"><path d="{network}" stroke="#527989" stroke-width=".7" opacity=".21"/>'
        f'<path d="{mesh}" stroke="#7594a1" stroke-width="3.7" stroke-linecap="round"/></g>'
        f'<g class="connectors"><path d="{gaps}" stroke="white" stroke-width="7"/>'
        f'<path d="{gaps}" stroke="#734198" stroke-width="4" stroke-dasharray="6 3"/></g>'
    )


def shafts(data, level):
    marks = []
    for k, (y, x) in enumerate(data["lifts"][level]):
        marks.append(
            f'<g transform="translate({x},{y})"><title>电梯 E{k + 1} · F{level + 3} · 行 {y} 列 {x}</title>'
            '<rect x="-12" y="-12" width="24" height="24" rx="5" fill="#ffe29c" stroke="#994510" stroke-width="2"/>'
            + label(0, 5, f"E{k + 1}", 14, "#682809", 800, "middle")
            + "</g>"
        )
    return '<g class="connectors">' + "".join(marks) + "</g>"


def floor_svg(data, level, content=("", "", ""), info="", *, preview=False):
    sites, routes, cars = content
    position = f'x="{20 + 620 * level}" y="78" width="600" height="537"' if preview else ""
    return (
        f'<svg {position} viewBox="{WINDOW}" class="map" aria-label="F{level + 3} 室内巡检图" overflow="hidden">'
        '<rect x="50" y="169" width="800" height="716" rx="12" fill="#ffffff"/>'
        '<g class="geo">'
        + base(data, level)
        + f'<g class="sites">{sites}</g><g class="trails">{routes}</g>'
        + shafts(data, level)
        + '<g class="events"></g>'
        + f'<g class="cars">{cars}</g></g>'
        + f'<g class="info">{info}</g>'
        + '<path class="scale" d="M704 839v9h100v-9" stroke="#36576d" stroke-width="3" fill="none"/>'
        + '<g class="scale-label">'
        + label(754, 874, "10 格", 20, MUTED, 650, "middle")
        + "</g></svg>"
    )


def snapshot(data, frames, level):
    rows = [f["trained"] for f in frames[: P + 1]]
    nodes = data["nodes"]
    init = np.array(data["demand"][0])
    left = init.copy()
    for row in rows:
        for _, k, amount in row["take"]:
            left[k] -= amount
    indices = [i for i, (z, _, _) in enumerate(data["poi"]) if z == level]
    done = sum(left[i] == 0 for i in indices)
    fraction = 1 - left[indices].sum() / init[indices].sum()
    info = (
        label(75, 222, f"F{level + 3}", 40, INK, 800)
        + label(75, 259, f"采完 {done} / {len(indices)} 点", 21, MUTED)
        + label(821, 217, f"{fraction:.2%}", 34, TEAL, 800, "end")
        + label(821, 249, "当期采集率", 20, MUTED, 600, "end")
    )
    sites = "".join(
        point(x, y, 5 if left[i] else 3.8, "#d92d24" if left[i] else TEAL)
        for i, (z, y, x) in enumerate(data["poi"])
        if z == level
    )
    tracks, cars = [], []
    for a, color in enumerate(COLORS):
        path = []
        on_floor = False
        for row in rows:
            z, y, x = nodes[row["node"][a]]
            if z == level:
                path.append(("L" if on_floor else "M") + f"{x},{y}")
            on_floor = z == level
        if path:
            tracks.append(
                f'<path d="{" ".join(path)}" stroke="{color}" fill="none" opacity=".85" '
                'stroke-width="3.7" stroke-linecap="round" stroke-linejoin="round"/>'
            )
        if on_floor:
            cars.append(
                point(x, y, 16, color, width=3) + label(x, y + 7, a + 1, 20, "white", 800, "middle")
            )
    return floor_svg(data, level, (sites, "".join(tracks), "".join(cars)), info, preview=True)


def preview(data, frames, summary):
    first = summary["trained"]["first"]
    legend = "".join(
        point(43 + 110 * a, 651, 11, color) + label(63 + 110 * a, 658, f"车 {a + 1}", 18)
        for a, color in enumerate(COLORS)
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1260 694" '
        'font-family="system-ui, Noto Sans CJK SC, sans-serif">'
        '<rect width="1260" height="694" fill="#eff4f6"/>'
        + label(25, 48, "室内定位指纹巡检", 29, INK, 800)
        + label(305, 46, "MADRL-PosVCS   ·   Site 2   ·   第 1 期", 18, MUTED)
        + label(1233, 47, f"第 125 步   ·   当期采集率 {first:.2%}", 23, TEAL, 750, "end")
        + "".join(snapshot(data, frames, level) for level in (0, 1))
        + legend
        + point(637, 651, 6, TEAL)
        + label(652, 658, "已采完", 18)
        + point(754, 651, 6, "#d92d24")
        + label(769, 658, "有剩余", 18)
        + label(879, 658, "E1–E6 电梯", 18, "#914216")
        + label(1027, 658, "紫色虚线为跨接", 18, "#734198")
        + "</svg>"
    )


def player(data):
    html = Path(__file__).with_name("player.html").read_text(encoding="utf-8")
    panels = "".join(floor_svg(data, level) for level in (0, 1))
    return html.replace("__PANELS__", panels).replace("__COLORS__", json.dumps(COLORS))
