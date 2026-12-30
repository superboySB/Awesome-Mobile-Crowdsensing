"""Fixed original world, paired out-of-sample deployments, charge and data replay."""
import csv
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.ec3.report import _delta, _figure
from mcs.episode import paired_keys
from mcs.train import digest, load, write_json

from .policy import episode, make_actor
from .world import OBSTACLES, RADIUS, STATIONS, metrics, reset, scene

NAMES = {"random": "Random", "no_divert": "Pass-through", "edge": "Divert rule",
         "initial": "Initial", "repeat": "Repeated frame", "maddpg": "CNN + LSTM"}


def trace(history, points):
    states = jax.tree.map(lambda initial, rest: j.concatenate((initial[None], rest)), reset(), history)
    series = jax.device_get(jax.vmap(metrics, (0, None))(states, points))
    remaining = np.asarray(states.remaining, float)
    tick, target = np.nonzero(np.diff(remaining, axis=0))
    return {
        "pos": np.asarray(states.pos, float).round(4).tolist(),
        "stock": np.asarray(states.stock, float).round(3).tolist(),
        "energy": np.asarray(states.energy, float).round(3).tolist(),
        "changes": np.stack((tick + 1, target, remaining[tick + 1, target]), axis=1).round(5).tolist(),
        "series": {k: np.asarray(series[k], float).round(5).tolist()
                   for k in ("collection", "efficiency", "fairness", "energy", "charged", "refills")},
    }


def evaluate(run, out):
    cfg = json.loads((run / "full/config.json").read_text())
    initial = make_actor(cfg["seed"])
    models = {}
    for variant in ("full", "repeat"):
        branch = run / variant
        expected = {**cfg, "memory": int(variant == "full")}
        if json.loads((branch / "config.json").read_text()) != expected:
            raise ValueError(f"Unmatched configuration for {variant}")
        if digest(branch / "best.npz") != json.loads((branch / "run.json").read_text())["sha256"]:
            raise ValueError(f"Invalid checkpoint for {variant}")
        models["maddpg" if variant == "full" else variant] = load(branch / "best.npz", initial)
    points = scene()
    held_out = np.stack([scene(i, 1.) for i in range(51000, 51064)])
    keys = paired_keys(8549, 128)
    out.mkdir(parents=True, exist_ok=True)
    rows, paired = [], {}
    summary = {"reference": {}, "resampled": {}, "paired": {}}
    replay = {"points": points[:, :3].astype(float).round(5).tolist(), "walls": OBSTACLES, "radius": RADIUS,
              "stations": STATIONS.tolist(), "traces": {}}
    for label in NAMES:
        method = "maddpg" if label in ("initial", "repeat") else label
        actor = models.get(label, initial)
        memory = int(label != "repeat")
        n = 64 if label == "random" else 1
        scenarios = j.asarray(np.concatenate((np.repeat(points[None], n, axis=0), held_out)))
        draws = j.concatenate((keys[:n], keys[64:]))

        def trial(p, k, net, kind=method, frames=memory):
            return episode(p, net, k, method=kind, memory=frames, demand=cfg.get("demand", False))[0]

        scores = jax.jit(jax.vmap(trial, (0, 0, None)))(scenarios, draws, actor)
        scores = {k: np.asarray(v, float) for k, v in scores.items()}
        paired[label] = {k: v[n:] for k, v in scores.items()}
        for split, section in (("reference", slice(n)), ("resampled", slice(n, None))):
            summary[split][label] = {k: float(v[section].mean()) for k, v in scores.items()}
        for i in range(len(scenarios)):
            rows.append({"method": label, "scenario": "reference" if i < n else "resampled",
                         "id": i if i < n else 51000 + i - n, **{k: v[i] for k, v in scores.items()}})
        _, history = episode(points, actor, keys[0], method=method, memory=memory, tape=True, demand=cfg.get("demand", False))
        replay["traces"][label] = trace(history, points)
        print(label, "reference", round(scores["efficiency"][:n].mean(), 5),
              "resampled", round(scores["efficiency"][n:].mean(), 5))

    for label in NAMES:
        if label != "maddpg":
            summary["paired"][label] = {k: _delta(paired, label, k)
                                        for k in ("efficiency", "collection", "charged", "reward")}
    write_json(out / "summary.json", summary)
    with (out / "episodes.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    template = Path(__file__).with_name("replay.html").read_text()
    data = json.dumps(replay, allow_nan=False, separators=(",", ":"))
    (out / "replay.html").write_text(template.replace("/*DATA*/", data))
    with (run / "full/validation.csv").open() as stream:
        curve = list(csv.DictReader(stream))
    _figure(out, replay, curve, summary, cfg["imitation"], "e-Divert", NAMES)
