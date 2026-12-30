"""Paired deployment under fresh demands, shadowing and a separate building layout."""

import csv
import json
from dataclasses import replace

import jax
import numpy as np

from mcs.episode import paired_keys
from mcs.train import digest, load, write_json

from . import network, rollout
from .scene import Config, Scene


def restore(path):
    config = json.loads((path / "config.json").read_text())
    scene = Config(**config["scene"])
    cfg = config["training"]
    sha = digest(path / "best.npz")
    if sha != json.loads((path / "timing.json").read_text())["best_sha256"]:
        raise ValueError("Unexpected checkpoint digest")
    initial = network.init(jax.random.key(cfg["seed"]), scene.drones, cfg.get("gain_bias", 0.0))
    params = load(path / "best.npz", initial)
    with np.load(path / "best.npz", allow_pickle=False) as data:
        block = int(data["step"])
    return scene, initial, params, dict(**cfg, selected=block, sha256=sha)


def summarize(results):
    table = {}
    for name, scores in results.items():
        row = {k: float(np.mean(v, dtype=np.float64)) for k, v in scores.items()}
        for ref in ("legal", "frontier", "impala"):
            if ref in results:
                delta = scores["efficiency"].astype(np.float64) - results[ref]["efficiency"]
                row["delta_" + ref] = float(delta.mean())
                row["se_" + ref] = float(delta.std(ddof=1) / np.sqrt(len(delta)))
                row["wins_" + ref] = float(np.mean(delta > 0))
        table[name] = row
    return table


def run(out, paths, pairs, seed):
    if pairs < 2:
        raise ValueError("Need at least two paired episodes")
    policies = {name: (name, None, 0) for name in ("random", "legal", "greedy", "frontier")}
    checkpoints = {}
    for i, path in enumerate(paths):
        if path.name in policies or path.name in ("mode", "initial"):
            raise ValueError("Use unique directory names")
        scene, initial, p, config = restore(path)
        heads = config["heads"]
        if i == 0:
            base = scene
            policies["initial"] = ("policy", initial, heads)
            policies["mode"] = ("mode", p, heads)
        if scene != base:
            raise ValueError("Compared policies must use the same scenario")
        policies[path.name] = ("policy", p, heads)
        checkpoints[path.name] = config
    out.mkdir(parents=True, exist_ok=False)
    summary = {
        "seed": seed,
        "pairs": pairs,
        "models": checkpoints,
        "terrain_seed": base.terrain_seed,
        "shifted_seed": base.terrain_seed + 1000,
    }
    rows = []
    tapes = {}
    keys = paired_keys(seed, pairs)
    for split, cfg in (("test", base), ("shifted", replace(base, terrain_seed=base.terrain_seed + 1000))):
        env = Scene(cfg)
        results = {}
        fns = {}
        for label, (method, p, heads) in policies.items():
            if (method, heads) not in fns:
                fns[method, heads] = rollout.evaluator(env, heads, method)
            fn = fns[method, heads]
            chunks = [jax.device_get(fn(p, keys[i : i + 16])) for i in range(0, pairs, 16)]
            metrics = results[label] = jax.tree.map(lambda *x: np.concatenate(x), *chunks)
            for i in range(pairs):
                rows.append(
                    dict(
                        split=split, policy=label, trial=i, **{k: float(v[i]) for k, v in metrics.items()}
                    )
                )
            print(
                f"{split:8s} {label:14s} {metrics['efficiency'].mean():.4f} Mb/kJ "
                f"collected {metrics['collection'].mean():.2%}"
            )
            if split == "test" and label in ("frontier", paths[0].name):
                _, trace = rollout.evaluator(env, heads, method, trace=True)(p, keys[:1])
                first, rest, actions = jax.device_get(trace)
                trajectory = jax.tree.map(lambda a, b: np.concatenate((a, b[:, 0])), first, rest)
                tapes[label] = (trajectory, actions[:, 0])
        summary[split] = summarize(results)
    with (out / "episodes.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "summary.json", summary)
    from .view import render

    render(out, Scene(base), tapes, summary, paths[0] / "validation.csv")
