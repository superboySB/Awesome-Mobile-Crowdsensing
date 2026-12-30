"""Deterministic replay of one measured episode from the published policy."""

import itertools

import jax
import numpy as np

from mcs.player import box, dot, draw, label, plot, project, route
from mcs.train import load

from . import maps, ppo, world
from .__main__ import NAMES
from .view import road_network

BRANCH = "jax-hi-madrl"
ALGORITHM = "h-CoPO + i-EOI · team efficiency"
CHECKPOINT = "experiments/hi/NCSU/gain/best.npz"
SEED, STEPS = 9832, world.STEPS
PAPER, INK, MUTED = "#e8eff1", "#103447", "#516c79"
FLEET = ["#166bd6", "#068888", "#c94a35", "#9c44aa"]


def rnd(v):
    return np.asarray(v, float).round(4).tolist()


def record():
    city = "NCSU"
    m = maps.read(city)
    roads, via = road_network(city)
    params = load(CHECKPOINT, ppo.init(0))
    key = jax.random.key(SEED)
    start = world.reset(m, key, False)
    metrics, tape = jax.device_get(
        jax.jit(lambda p: ppo.execute(m, p, key, "policy", shifted=False, trace=True, events=True))(params)
    )
    pos, (relay, agent, pid, success), bits, volume, nodes = tape
    frames = [
        {
            "step": 0,
            "pos": rnd(start.pos),
            "paths": [[], []],
            "relay": [],
            "load": rnd(start.load),
            "sent": [0] * 4,
            "links": [],
            "collection": 0.0,
        }
    ]
    prev = np.asarray(start.node)
    for t, loc in enumerate(nodes):
        paths = [rnd(via(int(a), int(b))) for a, b in zip(prev, loc, strict=True)]
        frames.append(
            {
                "step": t + 1,
                "pos": rnd(pos[t]),
                "paths": paths,
                "relay": relay[t].tolist(),
                "load": rnd(bits[t]),
                "sent": rnd(volume[t]),
                "links": [
                    [int(agent[t, k]), int(pid[t, k]), float(success[t, k])]
                    for k in np.flatnonzero(success[t] > 0)
                ],
                "collection": float(1 - bits[t].sum() / 200000),
            }
        )
        prev = loc
    return {
        "city": city,
        "frames": frames,
        "points": rnd(m.points[0]),
        "extent": rnd(m.bounds),
        "roads": [rnd(seg) for seg in roads],
        "metrics": dict(zip(NAMES, metrics.tolist(), strict=True)),
    }


def audit(data):
    frames = data["frames"]
    for old, new in itertools.pairwise(frames):
        np.testing.assert_allclose(sum(old["load"]) - sum(new["load"]), sum(new["sent"]), atol=0.015)
        sent = np.zeros(4)
        received = np.zeros(len(old["load"]))
        for a, b, v in new["links"]:
            sent[a] += v
            received[b] += v
        np.testing.assert_allclose(sent, new["sent"], atol=0.001)
        np.testing.assert_allclose(received, np.array(old["load"]) - new["load"], atol=0.001)
        for i, path in enumerate(new["paths"]):
            np.testing.assert_allclose(path[0], old["pos"][2 + i], atol=0.02)
            np.testing.assert_allclose(path[-1], new["pos"][2 + i], atol=0.02)
        if any(j not in (0, 1) for j in new["relay"]):
            raise ValueError("Invalid relay")
    np.testing.assert_allclose(frames[-1]["collection"], data["metrics"]["collection"], atol=1e-5)


def coords(data):
    # Campus x increases southward, y eastward.
    screen = project(data["extent"][::-1], 35, 52, 660, 545, False)
    return lambda p: screen(p[::-1])


def render(data):
    xy = coords(data)
    frames = data["frames"]
    base = box(18, 19, 689, 605, "#f9fbfb", 15)
    roads = " ".join("M" + " ".join("{:.1f},{:.1f}".format(*xy(p)) for p in seg) for seg in data["roads"])
    base += '<clipPath id="bounds"><rect x="24" y="40" width="679" height="556"/></clipPath>'
    base += f'<path d="{roads}" fill="none" stroke="#c6d3d8" stroke-width="1.6" class="streets" clip-path="url(#bounds)"/>'
    base += label(40, 49, "NCSU    /    DIRECTED ROAD NETWORK", MUTED, 15, 700)
    base += label(680, 49, "N ↑", MUTED, 16, 700, "end")
    base += label(39, 612, "Roads © OpenStreetMap contributors", MUTED, 14)
    base += label(687, 612, "● Demand       ◇ UAV       ■ Car", INK, 16, 700, "end")
    base += label(739, 50, "h-CoPO  +  i-EOI", FLEET[0], 16, 700)
    base += label(739, 98, "Air-to-road relay", INK, 39, 800)
    base += label(739, 138, "2 UAVs    /    2 cars    /    100 demand sites", MUTED, 17)
    base += box(739, 160, 391, 170, INK, 14)
    base += label(760, 193, "UPLOADED", PAPER, 14, 700)
    base += plot([f["collection"] for f in frames], (763, 266, 338, 43), 1.0, "#7fe8ce")
    base += label(740, 368, "Relay assignment", INK, 20, 700)
    base += label(1126, 368, "Mbit this slot", MUTED, 15, 600, "end")
    base += label(740, 557, "Final energy efficiency", MUTED, 16, 600)
    base += label(740, 605, f"{data['metrics']['efficiency']:.3f}", INK, 42, 700)
    base += label(1127, 599, f"Jain   {data['metrics']['jain']:.3f}", INK, 19, 700, "end")
    return draw(
        data,
        base,
        moment,
        54,
        PAPER,
        INK,
        FLEET[0],
        {
            "streets": "校园路网",
            "paths": "最近 22 步",
            "relay": "中继连线",
            "sites": "剩余需求",
            "links": "成功采集",
        },
    )


def moment(data, i):
    xy = coords(data)
    frames = data["frames"]
    f = frames[i]
    layer = '<g class="sites">'
    for p, remaining in zip(data["points"], f["load"], strict=True):
        layer += dot(xy(p), round(1.5 + 3.2 * remaining / 2000, 1), INK if remaining else "#90a1ad")
    layer += "</g>"
    for a, b, _ in f["links"]:
        layer += route(
            [xy(f["pos"][a]), xy(data["points"][b])], FLEET[a], 1.7, 'class="links" stroke-dasharray="2 3"'
        )
    for a, b in enumerate(f["relay"]):
        layer += route(
            [xy(f["pos"][a]), xy(f["pos"][2 + b])], INK, 2, 'class="relay" stroke-dasharray="5 3"'
        )
    for a, c in enumerate(FLEET):
        recent = frames[max(0, i - 22 + int(a >= 2)) : i + 1]
        trail = [g["pos"][a] for g in recent] if a < 2 else [p for g in recent for p in g["paths"][a - 2]]
        if trail:
            layer += route([xy(p) for p in trail], c, 3.1, 'class="paths"')
        x, y = xy(f["pos"][a])
        transform = f"translate({x:.1f} {y:.1f}) rotate({45 if a < 2 else 0})"
        layer += (
            f'<g transform="{transform}">'
            + box(-9, -9, 18, 18, "white", 3)
            + box(-7, -7, 14, 14, c, 2)
            + "</g>"
        )
        y = 402 + 35 * a
        name = ("UAV " if a < 2 else "Car ") + str(a % 2 + 1)
        if a < 2 and i:
            name += f" → Car {f['relay'][a] + 1}"
        layer += label(740, y, name, c, 17, 700) + label(1126, y, f"{f['sent'][a]:,.1f}", c, 18, 700, "end")
    layer += label(758, 244, f"{100 * f['collection']:.2f}%", PAPER, 43, 700)
    layer += label(1106, 229, f"{10 * i} s", "#7fe8ce", 23, 700, "end")
    layer += box(763 + 338 * i / STEPS, 264, 1.5, 49, PAPER)
    return layer
