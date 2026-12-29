"""Deterministic comparison, per-map bootstrap intervals and offline replay."""
import csv
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.train import digest, load, write_json

from .learn import rollout
from .policy import make_actor
from .world import BASE, OBSTACLES, RADIUS, metrics, reset, scene

NAMES = {"random": "Random", "rule": "Threshold rule",
         "initial": "Initial", "plain": "PPO", "emd": "PPO + EMD"}


def trace(history, points, stock):
    states = jax.tree.map(lambda initial, rest: j.concatenate((initial[None], rest[:, 0])), reset(stock=stock), history)
    series = jax.device_get(jax.vmap(metrics, (0, None))(states, points))
    remaining = np.asarray(states.remaining, float)
    tick, target = np.nonzero(np.diff(remaining, axis=0))
    return {
        "pos": np.asarray(states.pos, float).round(4).tolist(),
        "stock": np.asarray(states.stock, float).round(3).tolist(),
        "mode": np.asarray(states.charge_mode, int).tolist(),
        "energy": np.asarray(states.energy, float).round(3).tolist(),
        "changes": np.stack((tick + 1, target, remaining[tick + 1, target]), axis=1).round(5).tolist(),
        "series": {k: np.asarray(series[k], float).round(5).tolist()
                   for k in ("collection", "efficiency", "fairness", "energy", "charged", "refills")},
    }


def _delta(paired, method, metric):
    diff = paired["emd"][metric] - paired[method][metric]
    samples = np.random.default_rng(713).choice(diff, (10000, len(diff)), replace=True).mean(1)
    return {"mean": float(diff.mean()), "wins": int((diff > 0).sum()),
            "ci95": np.percentile(samples, [2.5, 97.5]).tolist()}


def single_agent(stock):
    """Independent control on the mismatched one-UAV / 256 site record."""
    p = scene(sites=256)
    result = {}
    for method in ("random", "rule"):
        batch = 64 if method == "random" else 1
        maps = j.asarray(np.repeat(p[None], batch, axis=0))
        rows, _ = rollout(None, maps, jax.random.key(2211), stock, method, agents=1)
        result[method] = {k: float(j.mean(v)) for k, v in rows.items()}
    return result


def evaluate(run, out):
    cfg = json.loads((run / "emd/config.json").read_text())
    initial = make_actor(cfg["seed"])
    models = {}
    for variant in ("emd", "plain"):
        branch = run / variant
        expected = {**cfg, "eta": .3 if variant == "emd" else 0.}
        if json.loads((branch / "config.json").read_text()) != expected:
            raise ValueError(f"Unmatched configuration for {variant}")
        metadata = json.loads((branch / "run.json").read_text())
        for file, key in (("best.npz", "sha256"), ("emd.npz", "emd_sha256")):
            if digest(branch / file) != metadata[key]:
                raise ValueError(f"Invalid {file} checkpoint for {variant}")
        models[variant] = load(branch / "best.npz", initial)
    points = scene()
    held_out = np.stack([scene(i, True) for i in range(30000, 30064)])
    out.mkdir(parents=True, exist_ok=True)
    rows, paired = [], {}
    summary = {"reference": {}, "resampled": {}, "paired": {}, "record256": single_agent(cfg["stock"])}
    replay = {"points": points[:, :3].astype(float).round(5).tolist(), "walls": OBSTACLES, "radius": RADIUS,
              "stations": BASE.tolist(), "traces": {}}
    for label in NAMES:
        method = label if label in ("random", "rule") else "ppo"
        actor = models.get(label, initial)
        n = 64 if label == "random" else 1
        scenarios = j.asarray(np.concatenate((np.repeat(points[None], n, axis=0), held_out)))
        stats, history = rollout(actor, scenarios, jax.random.key(8549), cfg["stock"], method, tape=True)
        scores = {k: np.asarray(v, float) for k, v in stats.items()}
        paired[label] = {k: v[n:] for k, v in scores.items()}
        for split, section in (("reference", slice(n)), ("resampled", slice(n, None))):
            summary[split][label] = {k: float(v[section].mean()) for k, v in scores.items()}
        for i in range(len(scenarios)):
            rows.append({"method": label, "scenario": "reference" if i < n else "resampled",
                         "id": i if i < n else 30000 + i - n, **{k: v[i] for k, v in scores.items()}})
        replay["traces"][label] = trace(history, points, cfg["stock"])
        print(label, "reference", round(scores["efficiency"][:n].mean(), 5),
              "resampled", round(scores["efficiency"][n:].mean(), 5))

    for label in NAMES:
        if label != "emd":
            summary["paired"][label] = {k: _delta(paired, label, k)
                                        for k in ("efficiency", "collection", "charged", "fairness", "reward")}
    write_json(out / "summary.json", summary)
    with (out / "episodes.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    template = Path(__file__).with_name("replay.html").read_text()
    data = json.dumps(replay, allow_nan=False, separators=(",", ":"))
    (out / "replay.html").write_text(template.replace("/*DATA*/", data))
    with (run / "emd/validation.csv").open() as stream:
        curve = list(csv.DictReader(stream))
    _figure(out, replay, curve, summary)
    _comparison(out, run, "emd", "plain", ("PPO + EMD", "PPO"),
                (("efficiency", "Validation efficiency"), ("collection", "Validation collection ratio"),
                 ("forward", "Prediction error per joint decision"), ("bonus", "Intrinsic reward per decision")))


def _figure(out, replay, curve, summary):
    """Vector preview for code hosts that do not execute the HTML controls."""
    svg = [('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 530" '
           'font-family="system-ui,sans-serif" fill="#193349">'),
           '<rect width="1060" height="530" fill="#f4f7f8" rx="12"/>']

    def text(x, y, label, size=14, color="#193349", weight=500):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{label}</text>')

    text(30, 36, "DRL-CEWS" + "   /   100 sensing sites", 22, weight=650)
    text(30, 61, "Adapted map  ·  2 UAVs  ·  500 joint decisions", color="#527184")
    svg.append('<g transform="translate(30,482) scale(25,-25)"><rect width="16" height="16" fill="white"/>')
    for x, y, w, h in replay["walls"]:
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#8595a3"/>')
    for x, y, value in replay["points"]:
        svg.append(f'<circle cx="{x}" cy="{y}" r="{.05 + value * .08:.3f}" fill="#344354"/>')
    for x, y in replay.get("stations", ()):
        svg.append(f'<circle cx="{x}" cy="{y}" r="1.1" fill="#d5b900" fill-opacity=".25" stroke="#b79200" stroke-width=".05"/>')
    track = np.array(replay["traces"]["emd"]["pos"])
    for idx, color in enumerate(("#077e78", "#d35d22")):
        pts = " ".join(f"{x},{y}" for x, y in track[:, idx])
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width=".068"/>')
    svg.append('</g>')
    text(30, 509, "West UAV", color="#077e78", weight=700)
    text(142, 509, "East UAV", color="#b54715", weight=700)
    text(265, 509, "Point size = data volume", 13)
    text(480, 36, "Validation efficiency", 22, weight=650)
    text(480, 61, "64 validation maps   /   one point per evaluation", color="#527184")
    values = np.array([float(r["efficiency"]) for r in curve])
    steps = np.array([int(r["round"]) for r in curve])
    lo, hi = values.min() - .005, values.max() + .005
    for v in np.linspace(lo, hi, 3):
        y = 199 - 112 * (v - lo) / (hi - lo)
        text(481, y + 5, f"{v:.3f}", 12)
        svg.append(f'<path d="M530 {y}H1017" stroke="#cdd8dd"/>')
    pts = " ".join(f"{530+487*i/steps.max():.2f},{199-112*(v-lo)/(hi-lo):.2f}" for i, v in zip(steps, values))
    svg.append(f'<polyline points="{pts}" fill="none" stroke="#077e78" stroke-width="2.5"/>')
    text(530, 221, "0", 12)
    text(915, 221, f"Round {steps.max()}", 12)
    text(480, 263, "64 paired unseen maps", 21, weight=650)
    for x, heading in zip((480, 668, 770, 855, 948), ("Controller", "Collected", "Energy", "Filled", "Efficiency")):
        text(x, 292, heading, 13, color="#527184")
    for i, (label, row) in enumerate(summary["resampled"].items()):
        cells = [NAMES[label], f'{row["collection"]:.2%}', f'{row["energy"]:.2f}',
                 f'{row["charged"]:.1f}', f'{row["efficiency"]:.4f}']
        for x, item in zip((480, 668, 770, 855, 948), cells):
            text(x, 320 + 29 * i, item, 14, "#077e78" if label == "emd" else "#193349",
                 700 if label == "emd" else 500)
    (out / "overview.svg").write_text("\n".join([*svg, "</svg>"]) + "\n")


def _comparison(out, run, left, right, names, fields):
    """Compare paired runs on their shared validation set throughout training."""
    curves = []
    for variant in (left, right):
        with (run / variant / "validation.csv").open() as stream:
            curves.append(list(csv.DictReader(stream)))
    axis = np.array([float(row["transitions"]) for row in curves[0]])
    if not np.array_equal(axis, [float(row["transitions"]) for row in curves[1]]):
        raise ValueError("The validation rounds do not align")
    colors = ("#006c67", "#c05317")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 552" font-family="system-ui,sans-serif">',
           '<path d="M0 0h1060v552H0z" fill="#f4f7f8"/>']

    def text(x, y, label, color="#193349", size=14):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{label}</text>')

    text(30, 36, "Training comparison", size=22)
    for idx, name in enumerate(names):
        text(607 + 204*idx, 35, name, colors[idx], 18)
    text(30, 61, "Horizontal axis in joint decisions   /   no smoothing", "#527184")
    for idx, (key, title) in enumerate(fields):
        # Losses and bonus have no measurements before the first update.
        first = int(key in ("bonus", "forward", "imitation", "critic"))
        x0, y0 = 94 + 516*(idx % 2), 257 + 235*(idx // 2)
        text(x0, y0 - 147, title, size=17)
        values = np.array([[float(row[key]) for row in curve[first:]] for curve in curves])
        hi = max(1e-6, values.max()) * 1.02
        for level in (0., .5, 1.):
            y = y0 - 128*level
            text(x0 - 62, y + 4, f"{hi*level:.3g}", "#527184", 12)
            svg.append(f'<path d="M{x0} {y}h422" stroke="#cad7de"/>')
            text(x0 + 416*level - 6, y0 + 23, f"{axis[-1]*level/1e6:g}M", "#527184", 12)
        for k in (1, 0):
            pts = " ".join(f"{x0+422*t/axis[-1]:.2f},{y0-128*v/hi:.2f}" for t, v in zip(axis[first:], values[k]))
            dash = ' stroke-dasharray="5 3"' if k else ""
            svg.append(f'<polyline points="{pts}" fill="none" stroke="{colors[k]}" stroke-width="2"{dash}/>')
            svg.append(f'<circle cx="{x0+422}" cy="{y0-128*values[k, -1]/hi}" r="3" fill="{colors[k]}"/>')
    (out / "training.svg").write_text("\n".join([*svg, "</svg>"]) + "\n")
