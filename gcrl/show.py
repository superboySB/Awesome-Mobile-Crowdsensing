"""Deterministic replay of one measured episode from the published policy."""

import csv
import json
from pathlib import Path

import jax
import numpy as np

from mcs.episode import paired_keys
from mcs.player import box, dot, draw, label, plot, project, route

from . import model, plan, report
from .data import traces

BRANCH = "jax-gcrl-min-aoi"
ALGORITHM = "GCRL · gated motion + beam search"
CHECKPOINT = "experiments/gcrl/gated/ncsu/best.npz"
SEED, STEPS = 230815, 24
PAPER, INK, MUTED = "#f0f6ee", "#12392a", "#527765"
DRONES = ["#006c61", "#9c4f9b"]
QUEUE = "#c67128"


def record():
    path = Path(CHECKPOINT).parent
    w, _, p, _ = report.restore(path)
    cfg = json.loads((path / "summary.json").read_text())["planner"]
    xy = jax.numpy.asarray(traces(w.site, "test"))
    keys = paired_keys(SEED, 64)[:8]

    def simulate(params, method):
        def trial(key):
            return plan.episode(w, params, xy, key, 1.0, 0.0, **cfg, method=method, tape=True)

        return jax.tree.map(lambda x: x[0], jax.vmap(trial)(keys))

    metrics, tape = jax.jit(lambda p: simulate(p, "gcrl"))(p)
    states, action, nxt, _, _ = tape
    predictions = jax.jit(jax.vmap(lambda s: model.motion(w, p["motion"], s)))(states)
    _, greedy = jax.jit(lambda p: simulate(p, "greedy"))(p)
    frames = []
    for i in range(STEPS + 1):
        s = jax.tree.map(lambda x, i=i: x[i - 1], nxt) if i else jax.tree.map(lambda x: x[0], states)
        position = np.asarray(s.pos)
        people = np.asarray(s.people)
        target = np.asarray(predictions[i - 1]) if i else people
        received = ((people[:, None] - position) ** 2).sum(-1) <= w.radius**2
        # Keep anonymous observations per slot, no personal identifiers.
        order = np.lexsort(people.T)
        frames.append(
            {
                "step": i,
                "xy": position.tolist(),
                "age": np.asarray(s.age, int)[order].tolist(),
                "people": people[order].tolist(),
                "prediction": target[order].round(3).tolist(),
                "coverage": received[order].any(1).tolist() if i else [False] * len(people),
                "action": int(action[i - 1]) if i else None,
                "greedy": float(greedy[2].age[i - 1].mean()) if i else 1.0,
                "energy": s.energy.tolist(),
            }
        )
    return {
        "city": w.c.campus,
        "split": "test",
        "trial": 0,
        "frames": frames,
        "metrics": {k: float(v) for k, v in metrics.items()},
        "radius": w.radius,
        "planner": cfg,
        "extent": w.extent.tolist(),
    }


def audit(data):
    with Path(CHECKPOINT).with_name("episodes.csv").open() as file:
        reference = next(
            r
            for r in csv.DictReader(file)
            if r["split"] == "test" and r["method"] == "gcrl" and r["index"] == "0"
        )
    for k, v in data["metrics"].items():
        np.testing.assert_allclose(v, float(reference[k]), atol=1e-5)
    frames = data["frames"][1:]
    for f in frames:
        if [k == 1 for k in f["age"]] != f["coverage"]:
            raise ValueError("Coverage and freshness disagree")
    np.testing.assert_allclose(
        [np.mean([f[k] for f in frames]) for k in ("age", "coverage")],
        [data["metrics"][k] for k in ("aoi", "coverage")],
        atol=1e-5,
    )


def coords(data):
    return project(data["extent"], 49, 112, 685, 451)


def render(data):
    frames = data["frames"]
    cfg = data["planner"]
    base = label(39, 47, "NCSU    /    MOBILE SENSING", MUTED, 16, 700)
    base += label(39, 89, "Predicting a moving crowd", INK, 36, 800)
    base += label(767, 54, "GCRL   +   BEAM SEARCH", INK, 20, 750)
    base += label(767, 84, f"Depth {cfg['depth']}    /    width {cfg['width']}    /    81 actions", MUTED)
    base += box(40, 110, 697, 466, "#dfeadb", 10)
    for j in range(1, 12):
        base += box(40 + 697 * j / 12, 110, 1, 466, "#d2e1ce")
    for j in range(1, 8):
        base += box(40, 110 + 466 * j / 8, 697, 1, "#d2e1ce")
    base += (
        label(40, 612, "●  Refreshed", DRONES[0], 16, 700)
        + label(185, 612, "●  Waiting", QUEUE, 16, 700)
        + label(305, 612, "○  Predicted location", MUTED, 16, 700)
    )
    base += label(767, 139, "Current mean age", MUTED, 18, 650)
    base += label(767, 237, "Trajectory mean age", INK, 21, 700)
    for j, (name, values, c) in enumerate(
        [
            ("GCRL", [np.mean(f["age"]) for f in frames], DRONES[0]),
            ("Greedy", [f["greedy"] for f in frames], QUEUE),
        ]
    ):
        base += label(770 + j * 177, 279, f"{name}   {np.mean(values[1:]):.2f}", c, 18, 700)
        running = np.r_[1.0, np.cumsum(values[1:]) / np.arange(1, len(values))]
        base += plot(
            running, (769, 310, 345, 120), max(1, np.mean([f["greedy"] for f in frames]) * 1.25), c
        )
    base += box(761, 467, 364, 122, INK, 12)
    base += label(782, 503, "Covered users", PAPER, 16, 600) + label(
        960, 503, "Energy left", PAPER, 16, 600
    )
    base += label(767, 621, "Held-out slots 97–120   /   trial 0", MUTED, 16)
    return draw(
        data,
        base,
        moment,
        18,
        PAPER,
        INK,
        DRONES[0],
        {"predict": "预测位置", "area": "无线覆盖范围", "paths": "航迹"},
    )


def moment(data, i):
    xy = coords(data)
    frames = data["frames"]
    f = frames[i]
    scale = xy((1, 0))[0] - xy((0, 0))[0]
    layer = '<clipPath id="region"><rect x="40" y="110" width="697" height="466" rx="10"/></clipPath><g clip-path="url(#region)">'
    for a, c in enumerate(DRONES):
        loc = xy(f["xy"][a])
        layer += dot(
            loc,
            round(scale * data["radius"], 2),
            c,
            f'class="area" stroke="{c}" fill-opacity=".13" stroke-width="2"',
        )
        layer += route([xy(g["xy"][a]) for g in frames[max(0, i - 10) : i + 1]], c, 2.6, 'class="paths"')
        layer += dot(loc, 8, c, 'stroke="white" stroke-width="2"')
    for p, q, age, covered in zip(f["people"], f["prediction"], f["age"], f["coverage"], strict=True):
        layer += dot(xy(p), min(7, 3 + age // 5), DRONES[0] if covered else QUEUE)
        if i:
            layer += dot(xy(q), 8, "none", f'class="predict" stroke="{MUTED}" stroke-width="1"')
    layer += "</g>"
    layer += label(766, 196, f"{np.mean(f['age']):.2f}", INK, 47, 750) + label(
        1117, 187, f"{i * 15} s", MUTED, 19, 700, "end"
    )
    layer += box(769 + i * 345 / STEPS, 309, 1.6, 123, INK)
    layer += label(780, 555, f"{sum(f['coverage'])} / {len(f['people'])}", PAPER, 32, 700)
    layer += label(958, 555, f"{np.mean(f['energy']) / 359640:.1%}", PAPER, 32, 700)
    return layer
