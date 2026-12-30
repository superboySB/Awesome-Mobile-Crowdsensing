"""Replay a saturated two-UAV eFresh checkpoint on the original demand map."""

import argparse
import json
import sys
from pathlib import Path

import jax
import numpy as np

from mcs.player import box, dot, draw, export, label, plot, project, route
from mcs.train import digest, load

from . import mission as m
from . import ppo
from .__main__ import METRICS

BRANCH = "jax-drl-efresh"
ALGORITHM = "eFresh · saturated backhaul recurrent PPO"
CHECKPOINT = "experiments/efresh/volume/best.npz"
SEED, STEPS = 5531, m.H
BG, INK, STONE = "#fff9ee", "#322a24", "#78675d"
AIR = ["#bf4823", "#12736b"]
STAGES = ["#524c59", "#df7742", "#259988"]


def record():
    p = load(CHECKPOINT, ppo.init(0))
    stats, tape = jax.device_get(
        jax.jit(
            lambda net: ppo.flight(
                net,
                jax.random.key(SEED),
                2,
                jitter=False,
                trace=True,
                guard=True,
                reserve=True,
                trim=True,
                saturate=True,
            )
        )(p)
    )
    xy, _, cost, collisions, sent, durations, reward = tape
    frames = [
        {
            "step": 0,
            "pos": [[500, 500]] * 2,
            "events": [],
            "travel": [0.0, 0.0],
            "collect": [0.0, 0.0],
            "upload": [0.0, 0.0],
            "joules": [0.0, 0.0],
            "reward": 0.0,
            "mbit": 0.0,
            "hits": 0,
        }
    ]
    mbit = 0
    for i in range(STEPS):
        travel, collect, upload = durations[i].T
        mbit += float(sent[i].sum())
        frames.append(
            {
                "step": i + 1,
                "pos": xy[i].tolist(),
                "mbit": mbit,
                "travel": travel.tolist(),
                "collect": collect.tolist(),
                "upload": upload.tolist(),
                "joules": cost[i].tolist(),
                "reward": float(reward[i]),
                "hits": int(collisions[i].sum()),
                "events": [[int(a), int(b), float(sent[i, a, b])] for a, b in np.argwhere(sent[i] > 0)],
            }
        )
    return {
        "metrics": dict(zip(METRICS, stats.tolist(), strict=True)),
        "frames": frames,
        "nodes": m.POS.tolist(),
        "bits": m.BITS.tolist(),
        "walls": m.WALLS.tolist(),
    }


def audit(data):
    sent = 0
    received = np.zeros(len(data["nodes"]))
    for f in data["frames"]:
        sent += sum(amount for _, _, amount in f["events"])
        for aircraft, sensor, amount in f["events"]:
            radius = np.linalg.norm(np.subtract(data["nodes"][sensor], f["pos"][aircraft]))
            if amount <= 0 or radius > 60.0001 or f["upload"][aircraft] <= 0:
                raise ValueError("Invalid data transfer")
            received[sensor] += amount
        if np.any(received > np.asarray(data["bits"]) + 1e-4):
            raise ValueError("Duplicated delivery")
        np.testing.assert_allclose(
            10 * np.asarray(f["travel"]) + 5 * np.asarray(f["collect"]) + 0.398 * np.asarray(f["upload"]),
            f["joules"],
            atol=5e-5,
        )
        if any(sum(parts) > 60.0002 for parts in zip(f["travel"], f["collect"], f["upload"], strict=True)):
            raise ValueError("Overbooked 60-second slot")
        np.testing.assert_allclose(sent, f["mbit"], atol=0.002)
    np.testing.assert_allclose(sent / sum(data["bits"]), data["metrics"]["delivery"], atol=2e-6)
    np.testing.assert_allclose(
        sum(f["reward"] for f in data["frames"]), data["metrics"]["reward"], atol=1e-3
    )
    fraction = received / data["bits"]
    jain = fraction.mean() ** 2 / np.mean(fraction**2)
    np.testing.assert_allclose(jain, data["metrics"]["jain"], atol=2e-6)
    np.testing.assert_allclose(
        jain * data["metrics"]["delivery"] / data["metrics"]["used"],
        data["metrics"]["efficiency"],
        atol=2e-6,
    )
    np.testing.assert_allclose(
        sum(sum(f["joules"]) for f in data["frames"]) / 800000, data["metrics"]["used"], atol=2e-5
    )


xy = project((1000, 1000), 623, 56, 488, 488)


def render(data):
    frames = data["frames"]
    base = label(42, 44, "eFresh    /    DUAL UAV", AIR[0], 17, 800)
    base += label(42, 97, "One minute to deliver", INK, 43, 800)
    base += label(42, 136, "Flight, collection and backhaul share a 60 s slot.", STONE, 18)
    base += box(38, 159, 527, 198, "#f3e6d2", 16)
    for i, key in enumerate(["FLIGHT", "COLLECT", "UPLOAD"]):
        base += box(63 + 159 * i, 186, 14, 14, STAGES[i], 2) + label(
            85 + 159 * i, 199, key, STAGES[i], 15, 700
        )
    base += label(42, 403, "Base station receipts", INK, 22, 700)
    base += plot([f["mbit"] for f in frames], (45, 435, 508, 72), sum(data["bits"]), AIR[1])
    base += label(43, 554, "EPISODE ENERGY", STONE, 15, 700) + label(316, 554, "EFFICIENCY", STONE, 15, 700)
    base += label(41, 602, f"{data['metrics']['used'] * 800:.2f} kJ", INK, 34, 700)
    base += label(315, 602, f"{data['metrics']['efficiency']:.3f}", INK, 34, 700)
    base += box(605, 38, 524, 524, "#f3e6d2", 15)
    for x0, y0, x1, y1 in data["walls"]:
        a, b = xy((x0, y1))
        base += box(a, b, (x1 - x0) * 0.488, (y1 - y0) * 0.488, "#c2b29b", 2)
    base += "".join(dot(xy(p), 2.6, "#998e7c") for p in data["nodes"])
    base += label(605, 598, "1 km × 1 km", STONE, 16, 700) + label(
        1127, 598, "●  Sensors      ◉  Base station", STONE, 16, 700, "end"
    )
    return draw(data, base, moment, 91, BG, INK, AIR[0], {"paths": "飞行线路", "radio": "收发链路"})


def moment(data, i):
    frames = data["frames"]
    f = frames[i]
    layer = label(554, 43, f"SLOT {i:03d} / 500", STONE, 15, 700, "end")
    for a, c in enumerate(AIR):
        layer += route([xy(q["pos"][a]) for q in frames[max(0, i - 30) : i + 1]], c, 2.3, 'class="paths"')
        p = xy(f["pos"][a])
        if f["upload"][a] > 0:
            layer += route([p, xy((500, 500))], c, 2, 'class="radio" stroke-dasharray="7 4"')
        for k, b, v in f["events"]:
            if a == k:
                endpoint = xy(data["nodes"][b])
                layer += '<g class="radio">' + route([p, endpoint], c, 1.6) + dot(endpoint, 4, c) + "</g>"
        layer += dot(p, 7, c, 'stroke="white" stroke-width="2"')
        y = 233 + 62 * a
        layer += label(61, y + 6, "UAV " + str(a + 1), c, 17, 700)
        layer += box(153, y - 7, 379, 16, "#dcccb8", 3)
        x = 153
        for j, name in enumerate(["travel", "collect", "upload"]):
            v = f[name][a]
            layer += box(x, y - 7, 379 * v / 60, 16, STAGES[j], 3)
            layer += label(153 + 125 * j, y + 30, f"{v:.2f} s", STAGES[j], 15, 700)
            x += 379 * v / 60
    layer += dot(xy((500, 500)), 8, INK, 'stroke="#fff9ee" stroke-width="2"')
    layer += label(555, 403, f"{f['mbit']:,.1f} Mbit", AIR[1], 20, 700, "end")
    layer += box(45 + 508 * i / STEPS, 432, 1.7, 79, INK)
    return layer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.checkpoint.with_name("config.json").read_text())
    if (
        config["uavs"] != 2
        or not all(config.get(k) for k in ("guard", "reserve", "trim", "saturate"))
        or config["sha256"] != digest(args.checkpoint)
    ):
        parser.error("Expected a matching two-aircraft --guard --reserve --trim --saturate run")
    CHECKPOINT = str(args.checkpoint)
    export(sys.modules[__name__], args.output)
