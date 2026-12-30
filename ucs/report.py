"""Paired evaluation by rollout seed, including identical nominal and perturbed starts."""

import csv
from pathlib import Path

import jax
import numpy as np

from mcs.train import digest, load, write_json

from . import model
from .env import DT, T
from .learn import evaluate, keys

METHODS = ("hold", "random", "greedy", "patrol", "no-memory", "trained")
SEED = 970113


def record(w, trace):
    start, (pos, energy, last, ids, num) = trace
    links = []
    for indices, counts in zip(ids, num, strict=True):
        links.append([[int(i), int(indices[i, k]), int(counts[i, k])] for i, k in np.argwhere(counts > 0)])
    stale = (DT * np.arange(1, T + 1)[:, None] - last) > 100 * DT
    return {
        "points": np.vstack([start.pos[None], pos]).round(1).astype(float).round(1).tolist(),
        "links": [[]] + links,
        "overdue": [[]] + [np.flatnonzero(row).tolist() for row in stale],
        "energy": np.vstack([start.energy[None], energy]).astype(float).round(0).tolist(),
    }


def report(w, args):
    if args.episodes < 2 or not args.model:
        raise ValueError("Paired evaluation requires --episodes >= 2 and --model path/to/best.npz")
    out = Path(args.out)
    out.mkdir(exist_ok=False, parents=True)
    params = load(args.model, model.init(w, 0, args.deadline)[0])
    rows = []
    trials = keys(SEED, args.episodes)
    runs = {}
    summary = {
        "device": jax.devices()[0].device_kind,
        "seed": SEED,
        "city": w.name,
        "sha256": digest(args.model),
        "episodes": args.episodes,
        "jitter_m": args.jitter,
    }
    batch = min(16, args.episodes)
    for method in METHODS:
        test = jax.jit(jax.vmap(evaluate(w, method, True), (None, 0, None)))
        for group, jitter in (("nominal", 0.0), ("jitter", args.jitter)):
            for index in range(0, args.episodes, batch):
                stats, tape = jax.device_get(test(params, trials[index : index + batch], jitter))
                if group == "nominal" and index == 0:
                    runs[method] = record(w, jax.tree.map(lambda x: x[0], tape))
                for k in range(len(stats["aoi"])):
                    info = {key: float(v[k]) for key, v in stats.items()}
                    rows.append(dict(group=group, trial=index + k, policy=method, **info))
            means = {key: float(np.mean([r[key] for r in rows[-args.episodes :]])) for key in stats}
            summary.setdefault(group, {})[method] = means
            print(method, group, round(means["weighted_bar"], 2), round(means["violation"], 3), flush=True)
    for group in ("nominal", "jitter"):
        scores = np.array([r["weighted_bar"] for r in rows if r["group"] == group]).reshape(
            len(METHODS), -1
        )
        for method, diff in zip(METHODS, scores[:-1] - scores[-1]):
            summary[group][method]["delta_vs_trained"] = float(diff.mean())
            summary[group][method]["paired_se"] = float(diff.std(ddof=1) / len(diff) ** 0.5)
            summary[group][method]["wins_trained"] = int((diff > 0).sum())
    with (out / "episodes.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "results.json", summary)
    from .plots import draw

    draw(out, w, runs, Path(args.model).with_name("curve.csv"))
