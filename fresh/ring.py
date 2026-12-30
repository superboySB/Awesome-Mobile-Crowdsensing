"""Test on unseen launch points outside the full training support."""

import argparse
import csv
import json
from pathlib import Path

import jax
import numpy as np

from mcs.train import digest, load, write_json

from . import iqn, task

SEED = 84124
FIELDS = ("aoi", "energy", "coverage", "collisions")


def overlaps(seed=73, rounds=4000, actors=32):
    """Recreate training and evaluation launch keys without running policies."""

    def launches(keys):
        return jax.vmap(lambda k: iqn.starts(jax.random.split(k)[0], 2))(keys)

    def cycle(i):
        key = jax.random.fold_in(jax.random.key(seed + 300), i)
        return launches(jax.random.split(jax.random.split(key, 3)[0], actors))

    training = np.asarray(jax.jit(jax.vmap(cycle))(np.arange(1, rounds + 1))).reshape(-1, 2)
    train = set(map(tuple, training))
    val = set(map(tuple, np.asarray(launches(jax.random.split(jax.random.key(90213), 32)))))
    test = set(map(tuple, np.asarray(launches(jax.random.split(jax.random.key(84123), 128)))))
    return {
        "distinct_training": len(train),
        "distinct_validation": len(val),
        "distinct_test": len(test),
        "test_in_training": len(train & test),
        "test_in_validation": len(val & test),
        "center_seen": (task.CENTER, task.CENTER) in train,
    }


def sample(table, count=128):
    # Use valid hover, not just bounding-box membership. Exclude the entire
    # 5 x 5 training support for each aircraft. No repeated joint starts.
    radius = np.abs(task.STATES - task.STATES[task.CENTER]).max(1)
    valid = np.flatnonzero(np.isin(radius, [3, 4]) & np.asarray(table.valid[:, 60]))
    pool = np.array(np.meshgrid(valid, valid)).reshape(2, -1).T
    return np.random.default_rng(SEED).choice(pool, count, replace=False)


def report(output, model):
    output.mkdir(parents=True, exist_ok=False)
    table = task.build()
    starts = sample(table)
    keys = jax.random.split(jax.random.key(SEED), len(starts))
    params = load(model, iqn.init(0))
    previous = Path("experiments/fresh/iqn/73/best.npz")
    baseline = load(previous, iqn.init(0))
    means = {}
    rows = []
    results = {}
    for name in ("iqn", "previous", "greedy", "random"):

        def one(start, k, p, method=name):
            return iqn.rollout(table, p, k, float(method == "random"), method=method, start=start)[0]

        scores = np.asarray(
            jax.jit(jax.vmap(one, (0, 0, None)))(starts, keys, baseline if name == "previous" else params)
        )
        results[name] = scores[:, 0]
        means[name] = dict(zip(FIELDS, scores.mean(0).tolist(), strict=True))
        for index, values in enumerate(scores):
            rows.append(
                dict(
                    method=name,
                    index=index,
                    u1=int(starts[index, 0]),
                    u2=int(starts[index, 1]),
                    **dict(zip(FIELDS, values.tolist(), strict=True)),
                )
            )
    with (output / "starts.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name, values in results.items():
        delta = results["iqn"] - values
        means[name].update(
            delta=float(delta.mean()), paired_se=float(delta.std(ddof=1) / np.sqrt(len(delta)))
        )
    print(means)
    write_json(
        output / "summary.json",
        {
            "seed": SEED,
            "center_grid_overlap": overlaps(
                **{
                    k: v
                    for k, v in json.loads(model.with_name("config.json").read_text()).items()
                    if k in ("seed", "rounds", "actors")
                }
            ),
            "sha256": digest(model),
            "previous_sha256": digest(previous),
            "n": len(starts),
            "methods": means,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report(a.output, a.checkpoint)
