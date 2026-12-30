"""Independent paired evaluation and self-contained trajectory replay."""
import csv
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.episode import paired_keys
from mcs.train import digest, load, write_json

from .policy import episode, make_actor
from .world import OBSTACLES, RADIUS, metrics, reset, scene


def _actor(path, seed):
    saved = path / "best.npz"
    if digest(saved) != json.loads((path / "run.json").read_text())["sha256"]:
        raise ValueError(f"Actor checksum mismatch in {path}")
    return load(saved, make_actor(seed, json.loads((path / "config.json").read_text()).get("cnn", 0)))


def _trace(history, points):
    states = jax.tree.map(lambda initial, rest: j.concatenate((initial[None], rest)), reset(), history)
    series = jax.device_get(jax.vmap(metrics, (0, None))(states, points))
    remaining = np.asarray(states.remaining, int)
    tick, target = np.nonzero(np.diff(remaining, axis=0))
    return {
        "pos": np.asarray(states.pos, float).round(4).tolist(),
        "changes": np.stack((tick + 1, target, remaining[tick + 1, target]), axis=1).tolist(),
        "series": {k: np.asarray(series[k], float).round(5).tolist()
                   for k in ("collection", "efficiency", "fairness", "energy", "link", "collisions")},
    }


def _delta(paired, method, metric):
    diff = paired["maddpg"][metric] - paired[method][metric]
    samples = np.random.default_rng(713).choice(diff, (10000, len(diff)), replace=True).mean(1)
    return {"mean": float(diff.mean()), "wins": int((diff > 0).sum()),
            "ci95": np.percentile(samples, [2.5, 97.5]).tolist()}


def evaluate(run: Path, out: Path, plain: Path | None = None, variants=None):
    """One reference map and 64 paired, fully resampled maps."""
    config = json.loads((run / "config.json").read_text())
    link_range = config["link_range"]
    seed = config["seed"]
    init = make_actor(seed, config.get("cnn", 0))
    actors = {"random": init, "waypoint": init, "hover": init, "edge": init, "initial": init}
    if variants:
        actors = {"random": init, "edge": init, "initial": init}
        for name, changes in variants.items():
            if name != "full":
                folder = run.parent / name
                if json.loads((folder / "config.json").read_text()) != {**config, **changes}:
                    raise ValueError(f"Mismatched experimental settings in {name}")
                actors[name] = _actor(folder, seed)
    if plain is not None:
        plain_config = json.loads((plain / "config.json").read_text())
        if plain_config != {**config, "imitation": 0.}:
            raise ValueError("The ablation must use matching settings and zero imitation")
        actors["plain"] = _actor(plain, seed)
    actors["maddpg"] = _actor(run, seed)
    points = scene()
    base = 40000 if variants else 30000
    held_out = np.stack([scene(i, 1.) for i in range(base, base + 64)])
    keys = paired_keys(8549, 128)
    out.mkdir(parents=True, exist_ok=True)
    rows, paired = [], {}
    summary = {"reference": {}, "resampled": {}, "paired": {}}
    replay = {"points": points.astype(float).round(5).tolist(), "walls": OBSTACLES, "radius": RADIUS,
              "link_range": link_range, "traces": {}}
    for label, actor in actors.items():
        method = "maddpg" if label in ("initial", "plain", "single", "uniform", "vector") else label
        # Random has 64 independent draws on the fixed map. Deterministic
        # controllers have only one observation there, however many repeated runs.
        n = 64 if label == "random" else 1
        scenarios = j.asarray(np.concatenate((np.repeat(points[None], n, axis=0), held_out)))
        draws = j.concatenate((keys[:n], keys[64:]))

        def trial(p, k, net, kind=method):
            return episode(p, net, k, method=kind, link_range=link_range, local=config.get("local", 0))[0]

        scores = jax.jit(jax.vmap(trial, (0, 0, None)))(scenarios, draws, actor)
        scores = {k: np.asarray(v, float) for k, v in scores.items()}
        paired[label] = {k: v[n:] for k, v in scores.items()}
        for split, section in (("reference", slice(n)), ("resampled", slice(n, None))):
            summary[split][label] = {k: float(v[section].mean()) for k, v in scores.items()}
        for i in range(len(scenarios)):
            rows.append({"method": label, "scenario": "reference" if i < n else "resampled",
                         "id": i if i < n else base + i - n,
                         **{k: v[i] for k, v in scores.items()}})
        _, history = episode(points, actor, keys[0], method=method, tape=True, link_range=link_range, local=config.get("local", 0))
        replay["traces"][label] = _trace(history, points)
        print(label, "reference", round(scores["efficiency"][:n].mean(), 4),
              "resampled", round(scores["efficiency"][n:].mean(), 4))

    for label in actors:
        if label != "maddpg":
            summary["paired"][label] = {k: _delta(paired, label, k)
                                        for k in ("efficiency", "collection", "link", "reward")}
    write_json(out / "summary.json", summary)
    with (out / "episodes.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    template = Path(__file__).with_name("replay.html").read_text()
    if variants:
        template = template.replace("EC³", "Edics").replace("MADDPG + BC", "Edics CNN + 5 步 + PER")
    if not config["imitation"]:
        template = template.replace("MADDPG + BC", "MADDPG")
    data = json.dumps(replay, allow_nan=False, separators=(",", ":"))
    (out / "replay.html").write_text(template.replace("/*DATA*/", data))
    with (run / "validation.csv").open() as stream:
        curve = list(csv.DictReader(stream))
    _figure(out, replay, curve, summary, config["imitation"])


def _figure(out, replay, curve, summary, imitation):
    """Vector preview for code hosts that do not execute the HTML controls."""
    svg = [('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 530" '
           'font-family="system-ui,sans-serif" fill="#193349">'),
           '<rect width="1060" height="530" fill="#f4f7f8" rx="12"/>']

    def text(x, y, label, size=14, color="#193349", weight=500):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{label}</text>')

    name = "Edics" if "vector" in replay["traces"] else "DRL-EC³"
    text(30, 36, name + "   /   256 sensing sites", 22, weight=650)
    text(30, 61, "Original map  ·  2 UAVs  ·  500 joint decisions", color="#527184")
    svg.append('<g transform="translate(30,482) scale(25,-25)"><rect width="16" height="16" fill="white"/>')
    for x, y, w, h in OBSTACLES:
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#8595a3"/>')
    for x, y, value in replay["points"]:
        svg.append(f'<circle cx="{x}" cy="{y}" r="{.05 + value * .08:.3f}" fill="#344354"/>')
    track = np.array(replay["traces"]["maddpg"]["pos"])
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
    for x, title in zip((480, 668, 770, 855, 948), ("Controller", "Collected", "Energy", "Link", "Efficiency")):
        text(x, 292, title, 13, color="#527184")
    names = {"waypoint": "Waypoint", "edge": "Boundary rule", "hover": "Hover", "initial": "Untrained",
             "random": "Random", "maddpg": "MADDPG + BC", "plain": "MADDPG"}
    if "vector" in replay["traces"]:
        names.update(single="One step", uniform="Uniform replay", vector="No CNN", maddpg="CNN + 5-step + PER")
    for i, (label, row) in enumerate(summary["resampled"].items()):
        labels = [names["plain"] if label == "maddpg" and not imitation else names[label],
                  f'{row["collection"]:.2%}', f'{row["energy"]:.2f}', f'{row["link"]:.1%}', f'{row["efficiency"]:.4f}']
        for x, item in zip((480, 668, 770, 855, 948), labels):
            text(x, 320 + 29 * i, item, 14, "#077e78" if label == "maddpg" else "#193349",
                 700 if label == "maddpg" else 500)
    (out / "overview.svg").write_text("\n".join([*svg, "</svg>"]) + "\n")
