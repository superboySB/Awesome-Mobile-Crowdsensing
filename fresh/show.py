"""Deterministic replay of one measured episode from the published policy."""

import jax
import numpy as np

from mcs.player import box, dot, draw, label, plot, project, route
from mcs.train import load

from . import iqn, task

BRANCH = "jax-drl-freshmcs"
ALGORITHM = "RealAoI · stratified recurrent IQN"
CHECKPOINT = "experiments/fresh/terminal/best.npz"
SEED, STEPS = 84123, task.H
BG, INK, SKY = "#131425", "#f6f3ff", "#b1b4cb"
FLEET = ["#b59bff", "#40c8e9"]
HOT = "#ff8667"


def episode(tab, net, n):
    stats, tape = jax.device_get(
        jax.jit(lambda p: iqn.rollout(tab, p, jax.random.key(SEED), 0.0, n, jitter=False, trace=True))(net)
    )
    (pos, age), hits, cost = tape
    frames = [
        {
            "step": 0,
            "pos": [[800, 800]] * n,
            "ages": [1] * len(tab.nodes),
            "links": [[] for _ in range(n)],
            "kj": [0.0] * n,
        }
    ]
    centers = np.asarray(tab.xy)[pos] * 100
    for i in range(STEPS):
        frames.append(
            {
                "step": i + 1,
                "pos": centers[i].round(2).tolist(),
                "ages": age[i].astype(int).tolist(),
                "links": [np.flatnonzero(row).tolist() for row in hits[i]],
                "kj": cost[i].tolist(),
            }
        )
    return {
        "frames": frames,
        "metrics": dict(zip(["aoi", "kj_each", "coverage", "collisions"], stats.tolist(), strict=True)),
        "nodes": (np.asarray(tab.nodes) * 100).tolist(),
        "antennas": int(tab.nearest.shape[1] + 1),
        "walls": (np.asarray(task.WALLS) * 100).tolist(),
    }


def record():
    return episode(task.build(), load(CHECKPOINT, iqn.init(0)), 2)


def audit(data):
    age = np.ones(len(data["nodes"]))
    frames = data["frames"]
    distinct = 0
    for f in frames[1:]:
        age += 1
        for group in f["links"]:
            if len(group) >= data["antennas"] or len(group) != len(set(group)):
                raise ValueError("Invalid spatial multiplexing group")
            age[group] = 1
        distinct += (age == 1).sum()
        np.testing.assert_array_equal(age, f["ages"])
    np.testing.assert_allclose(
        distinct / (len(age) * (len(frames) - 1)), data["metrics"]["coverage"], atol=1e-6
    )
    np.testing.assert_allclose(np.mean([f["ages"] for f in frames]), data["metrics"]["aoi"], atol=1e-5)
    np.testing.assert_allclose(
        np.mean([sum(f["kj"]) for f in frames]) * len(frames) / len(frames[0]["kj"]),
        data["metrics"]["kj_each"],
        atol=0.001,
    )


xy = project((1600, 1600), 51, 85, 496, 496)


def render(data):
    frames = data["frames"]
    base = label(35, 49, "RealAoI   /   MIMO", INK, 29, 800)
    base += label(556, 48, f"{len(data['nodes'])} sensors    ·    20 s slots", SKY, 17, 500, "end")
    base += box(35, 69, 528, 528, "#212439", 15)
    for x, y, w, h in data["walls"]:
        l, t = xy((x, y + h))
        base += box(l, t, w * 0.31, h * 0.31, "#3c4059", 2)
    base += "".join(dot(xy(p), 2.5, "#848aa8") for p in data["nodes"])
    base += label(40, 626, "●  Age > 30 slots", HOT, 16, 700)
    if len(frames[0]["pos"]) == 2:
        base += label(228, 626, "UAV 1", FLEET[0], 16, 700) + label(355, 626, "UAV 2", FLEET[1], 16, 700)
    base += label(611, 54, "DISTRIBUTIONAL RL   /   IQN", FLEET[0], 16, 700)
    base += label(611, 105, "Spatial multiplexing", INK, 39, 800)
    base += label(611, 146, "Mean age now", SKY, 17, 600) + label(888, 146, "Episode mean", SKY, 17, 600)
    base += label(887, 203, f"{data['metrics']['aoi']:.2f}", INK, 46, 750)
    bounds = (618, 238, 480, 91)
    base += plot(
        [np.mean(f["ages"]) for f in frames], bounds, max(np.mean(f["ages"]) for f in frames), FLEET[0]
    )
    base += label(611, 388, "Packets per UAV", INK, 21, 700)
    base += label(1105, 388, f"{data['antennas']} antennas", SKY, 16, 600, "end")
    base += box(607, 526, 504, 79, "#262a41", 12)
    base += (
        label(626, 558, "Distinct updates", SKY, 16, 600)
        + label(810, 558, "Duplicates", SKY, 16, 600)
        + label(971, 558, "Team kJ", SKY, 16, 600)
    )
    return draw(
        data,
        base,
        moment,
        136,
        BG,
        INK,
        FLEET[0],
        {"links": "空间复用链路", "stale": "超 30 步点位", "routes": "采集轨迹"},
    )


def moment(data, i):
    frames = data["frames"]
    f = frames[i]
    layer = label(1100, 54, f"SLOT {i:03d}  /  {STEPS}", SKY, 16, 700, "end")
    layer += label(610, 203, f"{np.mean(f['ages']):.2f}", FLEET[0], 46, 750)
    layer += box(618 + 480 * i / STEPS, 230, 1.5, 106, SKY)
    layer += (
        '<g class="stale">'
        + "".join(dot(xy(p), 4, HOT) for p, age in zip(data["nodes"], f["ages"], strict=True) if age > 30)
        + "</g>"
    )
    for a, group in enumerate(f["links"]):
        c = FLEET[a % 2]
        loc = xy(f["pos"][a])
        layer += route(
            [xy(row["pos"][a]) for row in frames[max(0, i - 15) : i + 1]], c, 2.5, 'class="routes"'
        )
        layer += '<g class="links">'
        for j in group:
            dest = xy(data["nodes"][j])
            layer += route([loc, dest], c, 1.3) + dot(dest, 4, c)
        layer += "</g>" + dot(loc, 7, c, 'stroke="#131425" stroke-width="2"')
        if len(f["links"]) <= 4:
            y = 428 + a * min(48, 110 // len(f["links"]))
            layer += label(614, y, f"UAV {a + 1}", c, 18, 700)
            cap = data["antennas"] - 1
            stride = 310 / cap
            for j in range(cap):
                layer += box(
                    727 + stride * j, y - 18, stride * 0.8, 21, c if j < len(group) else "#353955", 4
                )
            layer += label(1102, y, str(len(group)), c, 23, 700, "end")
    if len(f["links"]) > 4:
        layer += label(
            614, 455, f"{len(f['links'])} UAVs · {sum(map(len, f['links']))} packets total", INK, 20, 700
        )
    unique = len(set().union(*f["links"]))
    layer += label(626, 589, unique, INK, 25, 700) + label(
        810, 589, sum(map(len, f["links"])) - unique, HOT, 25, 700
    )
    layer += label(971, 589, f"{sum(f['kj']):.2f}", INK, 25, 700)
    return layer
