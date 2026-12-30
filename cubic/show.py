"""Deterministic replay of one measured episode from the published policy."""

import jax
import numpy as np

from mcs.player import box, dot, draw, label, plot, project, route
from mcs.train import load

from .env import A, E, T, World
from .model import init
from .report import SEED, simulate

BRANCH = "jax-human-drone-sc"
ALGORITHM = "FD-MAPPO · Cubic Map · entropy target"
CHECKPOINT = "release/capped/KAIST/best.npz"
STEPS = T
NIGHT, INK, SKY, MINT = "#122132", "#f2f6fa", "#a5bcd0", "#86e9cd"
FLEET = ["#ffc167", "#92eae6", "#ff929a", "#c49aff", "#76bdf9", "#f4ee96"]


def as_list(x):
    return np.asarray(x, dtype=float).round(5).tolist()


def record():
    w = World("KAIST")
    with np.load(CHECKPOINT, allow_pickle=False) as z:
        scale = float(z["flight_scale"])
    p = load(CHECKPOINT, init(0))
    key = jax.random.fold_in(jax.random.key(SEED), 0)
    start = w.reset(jax.random.split(key)[0])
    stats, tape = jax.device_get(simulate(w, "trained", scale, True)(p, key[None], 0.0, True))
    xy, energy, remaining, human, take, _hits, charge, rejected, steered = tape
    frames = [
        {
            "step": 0,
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
                "xy": as_list(xy[i]),
                "battery": as_list(energy[i]),
                "human": float(human[i].sum()),
                "air": float((start.initial - remaining[i] - human[i]).sum()),
                "charge": as_list(charge[i]),
                "uploads": [[int(a), int(b), float(take[i, a, b])] for a, b in np.argwhere(take[i] > 0)],
                "human_sites": [[int(b), float(delta[b])] for b in np.flatnonzero(delta > 0)],
                "rejected": int(rejected[i]),
                "steered": int(steered[i]),
            }
        )
    # Retain PoI totals and cooperative transfers, never publish pedestrian tracks.
    return {
        "city": w.name,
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


def coords(data):
    return project(data["extent"], 563, 49, 548, 545)


def render(data):
    xy = coords(data)
    frames = data["frames"]
    base = label(38, 48, "KAIST    /    HUMAN + DRONE", MINT, 16, 700)
    base += label(38, 98, "Shared collections", INK, 42, 800)
    base += label(38, 133, "FD-MAPPO    ·    Cubic Map    ·    local steering", SKY, 17)
    base += box(38, 154, 464, 116, "#203952", 10)
    base += label(58, 188, "COLLECTED", SKY, 14, 700) + label(275, 188, "ELAPSED", SKY, 14, 700)
    frames = data["frames"]
    for name, x, color in [("human", 38, MINT), ("air", 269, FLEET[0])]:
        base += label(x, 308, "People" if name == "human" else "Aircraft", color, 19, 700)
        base += plot([f[name] for f in frames], (x, 329, 206, 55), max(1, frames[-1][name]), color)
    base += label(38, 428, "Battery", INK, 19, 700) + label(462, 428, "Recharged", SKY, 16, 500, "end")
    base += label(38, 618, "Local edits", SKY) + label(240, 618, "Final vetoes", SKY)
    base += box(542, 24, 590, 582, "#182e44", 16)
    base += '<clipPath id="campus"><rect x="542" y="24" width="590" height="582" rx="16"/></clipPath><g clip-path="url(#campus)">'
    for p in data["walls"]:
        base += route(
            [xy(pt) for pt in p + [p[0]]], "#49637c", 1.1, 'style="fill:#304962" class="buildings"'
        )
    base += "</g>"
    base += "".join(dot(xy(p), 3.2, "#b2bfd0") for p in data["points"])
    for p in data["stations"]:
        x, y = xy(p)
        base += box(x - 7, y - 7, 14, 14, MINT, 2) + label(
            int(x), int(y) + 5, "+", NIGHT, 15, 800, "middle"
        )
    base += (
        label(561, 632, "+  Charging", MINT, 16, 700)
        + label(720, 632, "●  Collection site", SKY, 16, 600)
        + label(918, 632, "◯  People active", MINT, 16, 700)
    )
    return draw(
        data,
        base,
        moment,
        38,
        NIGHT,
        INK,
        MINT,
        {"buildings": "建筑", "routes": "飞行线路", "people": "人类采集点", "uploads": "无人机采集"},
    )


def moment(data, i):
    xy = coords(data)
    frames = data["frames"]
    f = frames[i]
    total = sum(data["demand"])
    layer = label(55, 244, "%.1f%%" % (100 * (f["human"] + f["air"]) / total), INK, 45, 800)
    minutes, seconds = divmod(i * 30, 60)
    layer += label(272, 244, f"{minutes:02d}:{seconds:02d}", INK, 45, 800)
    for name, x, c in [("human", 38, MINT), ("air", 269, FLEET[0])]:
        layer += label(x + 206, 308, "%.1f%%" % (100 * f[name] / total), c, 18, 600, "end")
        layer += box(x + 206 * i / T, 326, 1.5, 60, SKY)
    for k, c in enumerate(FLEET):
        y = 456 + k * 24
        layer += label(38, y, "U" + str(k + 1), c, 16, 700) + box(82, y - 12, 234, 11, "#263d55", 3)
        layer += box(82, y - 12, 234 * f["battery"][k] / E, 11, c, 3)
        layer += label(462, y, "+{:.2f}".format(f["charge"][k]), c, 16, 700, "end")
        layer += route([xy(g["xy"][k]) for g in frames[max(0, i - 23) : i + 1]], c, 2.1, 'class="routes"')
        layer += dot(xy(f["xy"][k]), 6, c, 'stroke="#122132" stroke-width="1.5"')
    for n, v in f["human_sites"]:
        layer += dot(xy(data["points"][n]), 6, "none", f'class="people" stroke="{MINT}" stroke-width="2"')
    for a, n, v in f["uploads"]:
        layer += route([xy(f["xy"][a]), xy(data["points"][n])], FLEET[a], 2, 'class="uploads"')
    layer += label(145, 619, f["steered"], MINT, 22, 700) + label(
        361, 619, f["rejected"], FLEET[0], 22, 700
    )
    return layer
