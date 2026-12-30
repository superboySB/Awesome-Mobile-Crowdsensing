"""Stress-test each saved controller on eight previously unused building layouts."""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

from mcs.episode import paired_keys
from mcs.train import write_json

from . import report, rollout, scene

LAYOUTS = range(2021, 2029)
SEED = 398104
COUNT = 32


def run(directory, models):
    directory.mkdir(parents=True, exist_ok=False)
    restored = {p.name: report.restore(p) for p in models}
    base = restored[models[0].name][0]
    result = {
        "seed": SEED,
        "count": COUNT,
        "models": {k: v[3]["sha256"] for k, v in restored.items()},
        "layouts": {},
    }
    rows = []
    for index in LAYOUTS:
        keys = paired_keys(SEED + index, COUNT)
        game = scene.Scene(replace(base, terrain_seed=index))
        evaluate = rollout.evaluator(game, 4)
        summary = result["layouts"][index] = {}
        for name, (spec, _, p, cfg) in restored.items():
            if spec != base or cfg["heads"] != 4:
                raise ValueError("Use the same task and four-head model for this test")
            measured = jax.device_get(evaluate(p, keys))
            for i in range(COUNT):
                rows.append(
                    dict(
                        layout=index,
                        policy=name,
                        trial=i,
                        **{k: float(v[i]) for k, v in measured.items()},
                    )
                )
            summary[name] = {k: float(np.mean(v, dtype=float)) for k, v in measured.items()}
        print(index, {k: v["efficiency"] for k, v in summary.items()})
    means = {
        k: float(np.mean([r[k]["efficiency"] for r in result["layouts"].values()])) for k in restored
    }
    result["mean_efficiency"] = means
    print(means)
    write_json(directory / "summary.json", result)
    with (directory / "episodes.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
