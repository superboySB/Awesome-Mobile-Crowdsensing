"""Deterministic replay of one measured episode from the published policy."""

import csv
import json
from pathlib import Path

import jax
import numpy as np

from mcs.episode import paired_keys
from mcs.player import aircraft, box, dot, draw, label, plot, project, route, viewport

from . import model, plan, report
from .data import traces
from .view import GEOMETRY

BRANCH = "jax-gcrl-min-aoi"
ALGORITHM = "GCRL · gated motion + beam search"
CHECKPOINT = "experiments/gcrl/gated/ncsu/best.npz"
SEED, STEPS = 230815, 24
PAPER, INK, MUTED = "#f0f6ee", "#12392a", "#527765"
DRONES = ["#006c61", "#9c4f9b"]
QUEUE = "#b85218"


# Upstream configs/config.py. The actor operates on angular cells, not metres.
GEO = {
    "bounds": GEOMETRY["ncsu"][0],
    "metres": GEOMETRY["ncsu"][1],
    "axis": ["east", "north"],
    "grid": [3600, 2450],
}


def record():
    path = Path(CHECKPOINT).parent
    w, _, p, _ = report.restore(path)
    cfg = json.loads((path / "summary.json").read_text())["planner"]
    xy = jax.numpy.asarray(traces(w.site, "test"))
    keys = paired_keys(SEED, 64)[:8]

    def simulate(params, method):
        def trial(key):
            return plan.episode(
                w, params, xy, key, 1.0, 0.0, **cfg, method=method, tape=True
            )

        return jax.tree.map(lambda x: x[0], jax.vmap(trial)(keys))

    metrics, tape = jax.jit(lambda p: simulate(p, "gcrl"))(p)
    states, action, nxt, _, _ = tape
    predictions = jax.jit(jax.vmap(lambda s: model.motion(w, p["motion"], s)))(states)
    _, greedy = jax.jit(lambda p: simulate(p, "greedy"))(p)
    frames = []
    for i in range(STEPS + 1):
        s = (
            jax.tree.map(lambda x, i=i: x[i - 1], nxt)
            if i
            else jax.tree.map(lambda x: x[0], states)
        )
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
                "coverage": received[order].any(1).tolist()
                if i
                else [False] * len(people),
                "action": int(action[i - 1]) if i else None,
                "greedy": float(greedy[2].age[i - 1].mean()) if i else 1.0,
                "energy": s.energy.tolist(),
            }
        )
    return {
        "city": w.c.campus,
        "geo": GEO,
        "split": "test",
        "trial": 0,
        "frames": frames,
        "metrics": {k: float(v) for k, v in metrics.items()},
        "radius": w.radius,
        "planner": cfg,
        "extent": w.extent.tolist(),
    }


def audit(data):
    if data["city"] != "ncsu" or data["geo"] != GEO or data["extent"] != GEO["grid"]:
        raise ValueError("NCSU map registration mismatch")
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


def bounds(data):
    return viewport(data, 24, 66, 637)


def coords(data):
    return project(data, bounds(data))


def render(data):
    frames = data["frames"]
    cfg = data["planner"]
    base = label(24, 43, "人群预测与空中采集", INK, 28, 800)
    base += label(
        661, 42, "美国 · 罗利    /    北卡罗来纳州立大学", MUTED, 16, 650, "end"
    )
    base += box(686, 24, 450, 595, "#ffffff", 18)
    base += label(712, 59, "NCSU    /    GCRL", DRONES[0], 18, 800)
    base += label(712, 93, "图网络预测与束搜索", INK, 26, 750)
    base += label(
        712,
        123,
        f"搜索深度 {cfg['depth']}   ·   宽度 {cfg['width']}   ·   81 个联合动作",
        MUTED,
        16,
        550,
    )
    base += label(712, 166, "当前平均信息年龄  /  步", MUTED, 17, 650)
    base += label(1110, 166, "已用时间", MUTED, 17, 650, "end")
    base += label(712, 273, "累计平均信息年龄  ·  下方标注全局均值", INK, 20, 700)
    series = [[np.mean(f["age"]) for f in frames], [f["greedy"] for f in frames]]
    for j in range(3):
        base += box(712, 335 + j * 53, 398, 1, "#d7e9e4")
    for j, (name, values, c) in enumerate(
        zip(("GCRL", "单步贪心"), series, (DRONES[0], QUEUE), strict=True)
    ):
        base += label(
            712 + j * 195, 308, f"{name}   {np.mean(values[1:]):.2f} 步", c, 17, 700
        )
        running = np.r_[1.0, np.cumsum(values[1:]) / np.arange(1, len(values))]
        base += plot(running, (712, 335, 398, 106), 12, c)
    base += box(708, 474, 403, 102, INK, 12)
    base += label(729, 505, "本步刷新人数", PAPER, 16, 600) + label(
        917, 505, "两机平均余电", PAPER, 16, 600
    )
    base += label(712, 602, "留出时隙 97–120   ·   起点 0   ·   每步 15 秒", MUTED, 16)
    for x, name, c in [
        (24, "● 已刷新", DRONES[0]),
        (128, "● 等待", QUEUE),
        (217, "◯ 预测位置", MUTED),
        (345, "━ 无人机 1", DRONES[0]),
        (478, "━ 无人机 2", DRONES[1]),
    ]:
        base += label(x, 626, name, c, 16, 700)
    return draw(
        data,
        base,
        moment,
        18,
        PAPER,
        INK,
        DRONES[0],
        {
            "people": "移动人员",
            "predict": "预测与偏差",
            "area": "覆盖范围",
            "paths": "航迹",
            "links": "本步覆盖",
        },
        bounds(data),
    )


def moment(data, i):
    xy = coords(data)
    frames = data["frames"]
    f = frames[i]
    _, _, w, h = bounds(data)
    # The environment uses a circle in grid space. In east/north metres this is an ellipse.
    rx, ry = np.array([w, h]) * data["radius"] / data["extent"]
    marks = ""
    for a, c in enumerate(DRONES):
        u, v = xy(f["xy"][a])
        marks += f'<ellipse class="area" cx="{u:.2f}" cy="{v:.2f}" rx="{rx:.2f}" ry="{ry:.2f}" fill="{c}" fill-opacity=".19" stroke="{c}" stroke-width="1.4"/>'
        if i:
            for p in f["people"]:
                if np.linalg.norm(np.subtract(p, f["xy"][a])) <= data["radius"]:
                    marks += route(
                        [(u, v), xy(p)], c, 1.5, 'class="links" stroke-dasharray="3 2"'
                    )
        tail = [xy(g["xy"][a]) for g in frames[max(0, i - 10) : i + 1]]
        marks += route(tail, "#fff", 5, 'class="paths"') + route(
            tail, c, 2.9, 'class="paths"'
        )
    for p, q, age, covered in zip(
        f["people"], f["prediction"], f["age"], f["coverage"], strict=True
    ):
        if i:
            marks += route(
                [xy(p), xy(q)], "#304535", 1.1, 'class="predict" stroke-dasharray="3 2"'
            )
            marks += dot(
                xy(q), 8, "none", 'class="predict" stroke="#223a32" stroke-width="1.1"'
            )
        marks += f'<g class="people"><title>信息年龄 {age} 步</title>'
        marks += (
            dot(
                xy(p),
                min(6.7, 4 + age / 7),
                DRONES[0] if covered else QUEUE,
                'stroke="white" stroke-width="1.3"',
            )
            + "</g>"
        )
    for a, c in enumerate(DRONES):
        marks += aircraft(xy(f["xy"][a]), c, a + 1)
    panel = label(710, 221, f"{np.mean(f['age']):.2f}", INK, 48, 770)
    panel += label(1110, 216, f"{i * 15} 秒", INK, 28, 650, "end")
    panel += box(712 + i * 398 / STEPS, 329, 1.5, 117, INK)
    panel += label(
        728, 551, f"{sum(f['coverage'])} / {len(f['people'])}", PAPER, 32, 720
    )
    panel += label(916, 551, f"{np.mean(f['energy']) / 359640:.1%}", PAPER, 32, 720)
    return marks, panel
