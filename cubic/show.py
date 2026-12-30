"""Deterministic replay of one measured episode from the published policy."""

import jax
import numpy as np

from mcs.player import aircraft, box, dot, draw, label, plot, project, route, viewport
from mcs.train import load

from .env import A, E, T, World
from .model import init
from .plots import LIMITS
from .report import SEED, simulate

BRANCH = "jax-human-drone-sc"
ALGORITHM = "FD-MAPPO · Cubic Map · entropy target"
CHECKPOINT = "release/capped/KAIST/best.npz"
STEPS = T
NIGHT, INK, SKY, MINT = "#122132", "#f2f6fa", "#a5bcd0", "#86e9cd"
FLEET = ["#ffc167", "#92eae6", "#ff929a", "#c49aff", "#76bdf9", "#f4ee96"]


def as_list(x):
    return np.asarray(x, dtype=float).round(5).tolist()


# Geographic limits and metric field length from upstream KAIST/conf.py.
GEO = {
    "bounds": LIMITS["KAIST"],
    "metres": [1398.7771125501713, 1321.4651750377916],
    "axis": ["east", "north"],
    "density_cell_m": 25,
}


def occupancy(points):
    """Publish only anonymous aggregate counts inside the field, with no trajectories."""
    size = np.asarray(GEO["metres"])
    width = GEO["density_cell_m"]
    inside = points[((points >= 0) & (points < size)).all(-1)]
    cells, count = np.unique((inside // width).astype(int), axis=0, return_counts=True)
    # Place each cell at its centre, including shorter cells on the edge.
    lower = cells * width
    centre = (lower + np.minimum(lower + width, size)) / 2
    return [
        [round(float(x), 4), round(float(y), 4), int(n)]
        for (x, y), n in zip(centre, count, strict=True)
    ]


def record():
    w = World("KAIST")
    with np.load(CHECKPOINT, allow_pickle=False) as z:
        scale = float(z["flight_scale"])
    p = load(CHECKPOINT, init(0))
    key = jax.random.fold_in(jax.random.key(SEED), 0)
    start = w.reset(jax.random.split(key)[0])
    stats, tape = jax.device_get(
        simulate(w, "trained", scale, True)(p, key[None], 0.0, True)
    )
    xy, energy, remaining, human, take, _hits, charge, rejected, steered = tape
    people = np.asarray(w.people)
    frames = [
        {
            "step": 0,
            "occupancy": occupancy(people[0]),
            "xy": as_list(start.xy),
            "battery": as_list(start.energy),
            "human": 0.0,
            "air": 0.0,
            "human_sites": [],
            "uploads": [],
            "charge": [0.0] * A,
            "rejected": 0,
            "steered": 0,
        }
    ]
    for i in range(T):
        delta = human[i] - (human[i - 1] if i else 0.0)
        frames.append(
            {
                "step": i + 1,
                "occupancy": occupancy(people[i]),
                "xy": as_list(xy[i]),
                "battery": as_list(energy[i]),
                "human": float(human[i].sum()),
                "air": float((start.initial - remaining[i] - human[i]).sum()),
                "charge": as_list(charge[i]),
                "uploads": [
                    [int(a), int(b), float(take[i, a, b])]
                    for a, b in np.argwhere(take[i] > 0)
                ],
                "human_sites": [
                    [int(b), float(delta[b])] for b in np.flatnonzero(delta > 0)
                ],
                "rejected": int(rejected[i]),
                "steered": int(steered[i]),
            }
        )
    # Retain PoI totals and cooperative transfers, never publish pedestrian tracks.
    return {
        "city": w.name,
        "geo": GEO,
        "trial": 0,
        "frames": frames,
        "metrics": {k: float(v[0]) for k, v in stats.items()},
        "points": as_list(w.poi),
        "demand": as_list(start.initial),
        "walls": [as_list(p) for p in w.polygons],
        "stations": as_list(w.sites),
        "extent": as_list(w.size),
        "flight_scale": scale,
    }


def audit(data):
    if data["city"] != "KAIST" or data["geo"] != GEO:
        raise ValueError("Unexpected KAIST map registration")
    np.testing.assert_allclose(data["extent"], GEO["metres"], atol=0.0001)
    total = sum(data["demand"])
    human = air = 0
    for f in data["frames"]:
        air += sum(v for _, _, v in f["uploads"])
        human += sum(v for _, v in f["human_sites"])
        np.testing.assert_allclose([air, human], [f["air"], f["human"]], atol=0.002)
        if {i for i, _ in f["human_sites"]} & {i for _, i, _ in f["uploads"]}:
            raise ValueError("Double-booked collection site")
    np.testing.assert_allclose(data["metrics"]["dcr"], (air + human) / total, atol=1e-5)
    np.testing.assert_allclose(
        [data["metrics"][s] for s in ["rejected", "changed", "charge"]],
        [f["rejected"], f["steered"], sum(f["charge"])],
        atol=0.001,
    )


def bounds(data):
    return viewport(data, 516, 30, 617)


def coords(data):
    return project(data, bounds(data))


def render(data):
    xy = coords(data)
    frames = data["frames"]
    base = label(28, 47, "韩国 · 大田    /    KAIST", MINT, 16, 700)
    base += label(28, 94, "人机协同采集", INK, 35, 800)
    base += label(28, 124, "FD-MAPPO    ·    Cubic Map    /    航前避障", SKY, 16, 600)
    base += box(27, 145, 460, 108, "#203952", 12)
    base += label(48, 178, "累计采集率", SKY, 16, 650) + label(
        284, 178, "已用时间", SKY, 16, 650
    )
    for name, x, color in [("human", 28, MINT), ("air", 266, FLEET[0])]:
        base += label(
            x, 295, "行人贡献" if name == "human" else "机群贡献", color, 17, 750
        )
        base += plot(
            [f[name] for f in frames],
            (x, 313, 216, 52),
            max(1, frames[-1][name]),
            color,
        )
        base += box(x, 369, 216, 1, "#3e5064")
    base += label(28, 409, "各机电量", INK, 18, 700) + label(
        482, 409, "累计补能", SKY, 15, 600, "end"
    )
    base += box(27, 582, 460, 43, "#203952", 8)
    base += label(43, 610, "局部调整", SKY) + label(268, 610, "最终否决", SKY)
    fixed = ""
    for p in data["walls"]:
        fixed += route(
            [xy(pt) for pt in p + [p[0]]],
            "#5c5d7a",
            0.95,
            'class="buildings" style="fill:#526381;fill-opacity:.27"',
        )
    fixed += "".join(
        dot(xy(p), 2.65, "#42536b", 'class="points" stroke="white" stroke-width=".8"')
        for p in data["points"]
    )
    for p in data["stations"]:
        x, y = xy(p)
        fixed += f'<g class="stations"><title>充电站</title>{box(x - 8, y - 8, 16, 16, "#004738", 3)}'
        fixed += label(x, y + 5, "+", MINT, 16, 800, "middle") + "</g>"
    for x, name, c in [
        (516, "＋ 充电站", MINT),
        (624, "● 采集点", SKY),
        (738, "● 人流密度", "#8dcaf9"),
        (864, "◯ 行人采集", MINT),
        (991, "━ 机群采集", FLEET[0]),
    ]:
        base += label(x, 636, name, c, 15, 650)
    return draw(
        data,
        base,
        moment,
        34,
        NIGHT,
        INK,
        MINT,
        {
            "buildings": "避障区",
            "points": "采集点",
            "stations": "充电站",
            "density": "人流",
            "people": "行人采集",
            "routes": "航迹",
            "uploads": "机群采集",
        },
        bounds(data),
        fixed,
    )


def moment(data, i):
    xy = coords(data)
    frames = data["frames"]
    f = frames[i]
    total = sum(data["demand"])
    panel = label(
        48, 228, "%.1f%%" % (100 * (f["human"] + f["air"]) / total), INK, 42, 800
    )
    minutes, seconds = divmod(i * 30, 60)
    panel += label(281, 228, f"{minutes:02d}:{seconds:02d}", INK, 42, 800)
    for name, x, c in [("human", 28, MINT), ("air", 266, FLEET[0])]:
        panel += label(
            x + 216, 295, "%.1f%%" % (100 * f[name] / total), c, 18, 650, "end"
        )
        panel += box(x + 216 * i / T, 310, 1.5, 59, SKY)
    marks = '<g class="density">'
    for x, y, count in f["occupancy"]:
        marks += f"<g><title>该网格内有 {count} 人</title>"
        marks += (
            dot(
                xy((x, y)),
                round(min(9, 2.6 + count**0.5), 2),
                "#147cc5",
                'fill-opacity=".64" stroke="#fff" stroke-width=".7"',
            )
            + "</g>"
        )
    marks += "</g>"
    for k, c in enumerate(FLEET):
        y = 438 + k * 25
        panel += label(28, y, f"U{k + 1}", c, 16, 700) + box(
            70, y - 12, 235, 11, "#293f59", 3
        )
        panel += box(70, y - 12, 235 * f["battery"][k] / E, 11, c, 3)
        panel += label(373, y, f"{f['battery'][k] / E:.1%}", c, 15, 600, "end")
        panel += label(480, y, "+{:.2f}".format(f["charge"][k]), c, 16, 650, "end")
        tail = [xy(g["xy"][k]) for g in frames[max(0, i - 23) : i + 1]]
        marks += route(tail, "#1a3142", 4.1, 'class="routes" opacity=".83"')
        marks += route(tail, c, 2.4, 'class="routes"')
    for n, v in f["human_sites"]:
        marks += f'<g class="people"><title>行人采集 {v:.3f}</title>'
        marks += (
            dot(xy(data["points"][n]), 6, "none", 'stroke="#006447" stroke-width="2.5"')
            + "</g>"
        )
    for a, n, v in f["uploads"]:
        target = xy(data["points"][n])
        marks += f'<g class="uploads"><title>无人机 {a + 1} 采集 {v:.3f}</title>'
        segment = [xy(f["xy"][a]), target]
        marks += route(segment, NIGHT, 5) + route(segment, FLEET[a], 3)
        marks += (
            dot(target, 5, FLEET[a], 'stroke="#182b3f" stroke-width="1.4"') + "</g>"
        )
    for k, c in enumerate(FLEET):
        marks += aircraft(xy(f["xy"][k]), c, k + 1)
    panel += label(149, 612, f"{f['steered']}", MINT, 22, 700)
    panel += label(378, 612, f"{f['rejected']}", FLEET[0], 22, 700)
    return marks, panel
