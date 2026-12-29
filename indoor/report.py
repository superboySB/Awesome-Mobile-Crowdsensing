"""Use identical noise and action uniforms for each member of a paired test."""

import csv
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.train import digest, load, write_json

from . import model
from .train import deploy

SEED = 709811


def read(path):
    params = load(path, model.init(0))
    with np.load(path, allow_pickle=False) as data:
        return params, float(data["prior"])


def evaluate(w, args):
    p, prior = read(args.model)
    n = args.episodes
    summary = {
        "device": jax.devices()[0].device_kind,
        "seed": SEED,
        "episodes": n,
        "sha256": digest(args.model),
        "prior": prior,
    }
    methods = ["random", "greedy", "patrol", "argmax"]
    if args.alternative:
        alternative, base = read(args.alternative)
        if base != 0:
            raise ValueError("Expected a checkpoint trained with --prior 0")
        methods.append("no-prior")
        summary["alternative_sha256"] = digest(args.alternative)
    methods.append("trained")
    path = Path(args.out)
    path.mkdir(parents=True, exist_ok=False)
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.key(SEED), i))(j.arange(n))
    rows = []
    traces = {}
    for method in methods:
        alt = method == "no-prior"
        run = deploy(w, "trained" if alt else method, 0.0 if alt else prior, record=True)
        for group, noise in (("noisy", 5.0), ("fixed", 0.0)):
            for start in range(0, n, 16):
                stats, trace = jax.device_get(
                    run(alternative if alt else p, keys[start : start + 16], noise)
                )
                if start == 0 and group == "noisy":
                    traces[method] = trace
                for i in range(len(stats["aoi"])):
                    row = {k: float(values[i]) for k, values in stats.items()}
                    rows.append(dict(group=group, policy=method, trial=start + i, **row))
            mean = {k: float(np.mean([row[k] for row in rows[-n:]])) for k in stats}
            summary.setdefault(group, {})[method] = mean
            print(
                group,
                method,
                f"collected {mean['collected']:.2%} missed {mean['violation']:.2%} repeat {mean['repeat']:.2%}",
                flush=True,
            )
    for group in ("noisy", "fixed"):
        selected = [row for row in rows if row["group"] == group]
        for name, sign in (("collected", 1), ("violation", -1), ("repeat", 1)):
            values = np.array([row[name] for row in selected]).reshape(len(methods), n)
            for method, diff in zip(methods[:-1], sign * (values[-1] - values[:-1]), strict=True):
                summary[group][method][f"gain_{name}"] = float(diff.mean())
                summary[group][method][f"se_{name}"] = float(diff.std(ddof=1) / np.sqrt(n))
    write_json(path / "results.json", summary)
    with (path / "episodes.csv").open("w") as stream:
        output = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        output.writeheader()
        output.writerows(rows)
    from .plots import draw

    draw(path, w, traces, Path(args.model).with_name("curve.csv"))
