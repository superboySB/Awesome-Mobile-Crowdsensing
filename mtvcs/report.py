"""Paired 400-step evaluations, with uncertainty across tasks and per-trial logs."""

import csv
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.episode import paired_keys
from mcs.train import digest, load, write_json

from . import agent, learn, rollout, world

GROUPS = {"train": (0, 14), "validation": (14, 16), "heldout": (16, 20), "all": (0, 20)}


def summarize(results):
    pooled = {}
    for group, (a, b) in GROUPS.items():
        table = {}
        for name, values in results.items():
            averages = {k: float(v[a:b].mean(dtype=np.float64)) for k, v in values.items()}
            for baseline in ("legal", "frontier"):
                diff = (values["efficiency"] - results[baseline]["efficiency"])[a:b].mean(
                    1, dtype=np.float64
                )
                averages["delta_" + baseline] = float(diff.mean())
                averages["se_" + baseline] = float(diff.std(ddof=1) / len(diff) ** 0.5)
            table[name] = averages
        pooled[group] = table
    return pooled


def save_csv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def restore(path):
    metadata = json.loads((path / "config.json").read_text())
    if metadata["tasks_sha256"] != world.CHECKSUM:
        raise ValueError("Incorrect task data")
    if json.loads((path / "timing.json").read_text())["best_sha256"] != digest(path / "best.npz"):
        raise ValueError("Incorrect model digest")
    init = agent.init(jax.random.key(metadata["training"]["seed"]))
    params = load(path / "best.npz", init)
    with np.load(path / "best.npz", allow_pickle=False) as values:
        meta = dict(step=int(values["step"]), sha256=digest(path / "best.npz"), **metadata["training"])
    return init, params, meta


def run(paths, out, pairs, seed, deploy=False):
    if pairs <= 0:
        raise ValueError("At least one trial per task required")
    policies = {name: (name, None) for name in ("random", "legal", "greedy", "frontier")}
    checkpoints = {}
    for i, path in enumerate(paths):
        if path.name in policies or path.name in ("initial", "mode"):
            raise ValueError(f"Choose a unique model directory name for {path}")
        init, params, meta = restore(path)
        if i == 0:
            policies["initial"] = ("routed" if meta.get("routed") else "learned", init)
            if not meta.get("routed"):
                policies["mode"] = ("mode", params)
        policies[path.name] = ("routed" if meta.get("routed") else "learned", params)
        checkpoints[path.name] = meta
    if deploy:
        policies["rules"] = ("rules", None)
        policies["assisted"] = ("assisted", policies[paths[0].name][1])
        policies["idle_rules"] = ("idle_rules", None)
        policies["efficient"] = ("efficient", policies[paths[0].name][1])
    out.mkdir(parents=True, exist_ok=False)
    routed = any(meta.get("routed") for meta in checkpoints.values())
    tasks = world.scenarios(routed)
    if routed:
        policies["route_rule"] = ("route_rule", None)
    ids = j.repeat(j.arange(20), pairs)
    keys = paired_keys(seed, 20 * pairs)
    evaluate = {k: rollout.evaluator(k) for k in {name for name, p in policies.values()}}
    rows = []
    by_task = []
    results = {}
    for label, (method, p) in policies.items():
        chunks = []
        for i in range(0, len(ids), 32):
            sl = slice(i, i + 32)
            chunk = evaluate[method](p, learn.indexed(tasks, ids[sl]), keys[sl])
            chunks.append(jax.device_get(chunk))
        metrics = results[label] = jax.tree.map(lambda *a: np.concatenate(a).reshape(20, pairs), *chunks)
        for i in range(20):
            by_task.append(
                dict(
                    policy=label,
                    task=i + 1,
                    **{k: float(v[i].mean(dtype=np.float64)) for k, v in metrics.items()},
                )
            )
            for r in range(pairs):
                rows.append(
                    dict(
                        policy=label,
                        task=i + 1,
                        trial=r,
                        **{k: float(v[i, r]) for k, v in metrics.items()},
                    )
                )
        print(
            f"{label:14s} held-out efficiency {metrics['efficiency'][16:].mean():.4f} "
            f"collection {metrics['collection'][16:].mean():.2%} fairness {metrics['fair'][16:].mean():.4f}"
        )
    summary = dict(seed=seed, pairs=pairs, models=checkpoints, **summarize(results))
    write_json(out / "summary.json", summary)
    save_csv(out / "episodes.csv", rows)
    save_csv(out / "by_task.csv", by_task)
    # A fixed preview chosen before measuring outcomes, task 17 and its first trial.
    tapes = {}
    task = learn.indexed(tasks, j.array([16]))
    for label in ("idle_rules", "efficient") if deploy else ("frontier", paths[0].name):
        method, p = policies[label]
        _, tape = rollout.evaluator(method, trace=True)(p, task, keys[16 * pairs : 16 * pairs + 1])
        start, nxt, _action = jax.device_get(tape)
        trajectory = jax.tree.map(lambda x, y: np.concatenate((x, y[:, 0])), start, nxt)
        tapes[label] = trajectory
    from .view import render

    render(
        out,
        jax.tree.map(lambda a: a[0], jax.device_get(task)),
        tapes,
        summary,
        Path(paths[0]) / "validation.csv",
    )
