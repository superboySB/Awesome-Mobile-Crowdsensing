"""Compare repeated fleet policies with uncertainty over paired test worlds."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .train import write_json

SEEDS = (31, 73, 211)
FIELDS = ("aoi", "response", "delay", "energy", "coverage", "score")


def summarize(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    methods = {}
    for method in ("MAPPO", "PG8"):
        table = []
        for seed in SEEDS:
            part = [x for x in rows if x["method"] == f"{method}-{seed}"]
            if [int(row["index"]) for row in part] != list(range(256)):
                raise ValueError((method, seed))
            table.append([[float(row[k]) for k in FIELDS] for row in part])
        methods[method] = np.mean(table, axis=0)
    delta = methods["PG8"] - methods["MAPPO"]
    rng = np.random.default_rng(349)
    draws = rng.integers(0, len(delta), size=(10000, len(delta)))
    intervals = np.quantile(delta[draws].mean(1), [0.025, 0.975], axis=0)
    return {
        k: {
            "MAPPO": methods["MAPPO"][:, i].mean().item(),
            "PG8": methods["PG8"][:, i].mean().item(),
            "PG8_minus_MAPPO": delta[:, i].mean().item(),
            "paired_worlds_ci95": intervals[:, i].tolist(),
        }
        for i, k in enumerate(FIELDS)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("runs/report/fleet"))
    args = parser.parse_args()
    results = summarize(args.folder / "episodes.csv")
    write_json(args.folder / "comparison.json", results)
    for k, v in results.items():
        print(k, v)
