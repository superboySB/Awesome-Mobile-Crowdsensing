"""Deterministic replay of one measured episode from the published policy."""

import jax
import numpy as np

from mcs.player import box, dot, draw, label, plot, project, route
from mcs.train import load

from . import learn, model, report
from .env import City, T

BRANCH = "jax-drl-ucs-aoi-threshold"
ALGORITHM = "Deadline GTrXL · IMPALA"
CHECKPOINT = "release/deadline/bj/best.npz"
SEED, STEPS = report.SEED, T
PAPER, INK, RED, MUTED = "#faf9f4", "#222325", "#ca4536", "#77746c"
FLEET = ["#007e71", "#276bc0", "#c88700"]


def record():
    return sample("bj", CHECKPOINT)


def sample(city, checkpoint):
    w = City(city)
    p = load(checkpoint, model.init(w, 0, True)[0])
    stats, tape = jax.device_get(jax.jit(learn.evaluate(w, trace=True))(p, learn.keys(SEED, 1)[0], 0.0))
    rows = report.record(w, tape)
    arrivals = np.asarray(w.arrived).sum(1)
    frames = []
    delivered = 0
    for t in range(T + 1):
        row = {name: values[t] for name, values in rows.items()}
        delivered += sum(x[2] for x in row["links"])
        frames.append(
            dict(step=t, seconds=t * 20, packets=delivered, arrived=int(arrivals[t - 1]) if t else 0, **row)
        )
    return {
        "city": {"bj": "Beijing", "sf": "San Francisco"}[city],
        "trial": 0,
        "frames": frames,
        "metrics": {k: float(v) for k, v in stats.items()},
        "nodes": np.asarray(w.points, float).round(2).tolist(),
        "zones": np.asarray(w.zones, float).round(2).tolist(),
        "extent": np.asarray(w.size, float).tolist(),
    }


def audit(data):
    packets = violations = 0
    for f in data["frames"]:
        packets += sum(n for _, _, n in f["links"])
        violations += len(f["overdue"])
        if f["packets"] != packets or packets > f["arrived"] or len(f["points"]) != 3:
            raise ValueError("Inconsistent FIFO events")
    np.testing.assert_allclose(
        data["metrics"]["collect"], packets / data["frames"][-1]["arrived"], atol=1e-6
    )
    np.testing.assert_allclose(
        data["metrics"]["violation"], violations / (len(data["nodes"]) * T), atol=1e-6
    )


def coords(data):
    return project(data["extent"], 55, 113, 533, 470)


def render(data):
    xy = coords(data)
    frames = data["frames"]
    base = label(42, 38, "BEIJING    /    FIFO    +    FLIGHT", RED, 15, 700)
    base += label(42, 81, "Deadline watch", INK, 39, 800)
    base += label(624, 50, "UCS   /   GATED TRANSFORMER-XL", INK, 18, 700)
    base += label(624, 79, "244 ground queues    ·    3 aircraft    ·    20 s per slot", MUTED)
    base += box(40, 102, 562, 493, "#eeece3", 6)
    for z in data["zones"]:
        base += route([xy(p) for p in z + [z[0]]], "#bdaaa3", 1, 'style="fill:#ded2c8"')
    base += "".join(dot(xy(p), 2.7, "#a6a29a") for p in data["nodes"])
    base += label(42, 624, "●  Queue sites       ", "#737068", 16, 600) + label(
        226, 624, "●  Overdue  > 2,000 s", RED, 16, 600
    )
    for i, c in enumerate(FLEET):
        base += label(438 + 55 * i, 624, "U" + str(i + 1), c, 17, 700)
    base += box(624, 102, 494, 126, INK, 6)
    base += label(646, 135, "TIME ELAPSED", PAPER, 14, 700) + label(
        867, 135, "LATE QUEUES", "#ffc4b8", 14, 700
    )
    base += label(628, 274, "Cumulative FIFO throughput", INK, 21, 700)
    base += label(628, 305, "arrivals", "#8c8a80", 15, 650) + label(
        726, 305, "collected", FLEET[0], 15, 650
    )
    for key, c in [("arrived", "#b5b0a6"), ("packets", FLEET[0])]:
        base += plot([f[key] for f in frames], (632, 326, 474, 90), frames[-1]["arrived"], c)
    base += label(628, 463, "Queues past the service deadline", INK, 21, 700)
    base += plot(
        [len(f["overdue"]) for f in frames],
        (632, 486, 474, 69),
        max(1, max(len(f["overdue"]) for f in frames)),
        RED,
    )
    base += label(628, 591, "Episode score", MUTED, 16) + label(
        628, 624, "{:.2f} weighted AoI-bar".format(data["metrics"]["weighted_bar"]), INK, 22, 700
    )
    base += label(
        1109, 622, "%.2f%% delivered" % (100 * data["metrics"]["collect"]), FLEET[0], 19, 700, "end"
    )
    return draw(
        data,
        base,
        moment,
        156,
        PAPER,
        INK,
        RED,
        {"paths": "飞行轨迹", "links": "成功传输", "late": "超时队列"},
    )


def moment(data, i):
    xy = coords(data)
    frames = data["frames"]
    f = frames[i]
    layer = '<g class="late">' + "".join(dot(xy(data["nodes"][j]), 4.4, RED) for j in f["overdue"]) + "</g>"
    for k, c in enumerate(FLEET):
        layer += route(
            [xy(q["points"][k]) for q in frames[max(0, i - 32) : i + 1]], c, 2.5, 'class="paths"'
        )
        loc = xy(f["points"][k])
        for a, b, n in f["links"]:
            if a == k:
                dst = xy(data["nodes"][b])
                layer += (
                    '<g class="links">'
                    + route([loc, dst], c, 1.5, 'stroke-dasharray="3 2"')
                    + dot(dst, 4, c)
                    + "</g>"
                )
        layer += dot(loc, 7, c, 'stroke="white" stroke-width="2"')
    minutes, seconds = divmod(f["seconds"], 60)
    layer += label(643, 194, f"{minutes:02d}:{seconds:02d}", PAPER, 48, 750)
    layer += label(866, 194, f"{len(f['overdue']):02d}", "#ffc4b8", 48, 750)
    layer += label(1107, 302, f"{f['packets']:,} / {f['arrived']:,} packets", INK, 17, 650, "end")
    x = 632 + i / T * 474
    for top, h in ((324, 95), (484, 73)):
        layer += box(x, top, 1.5, h, INK)
    return layer
