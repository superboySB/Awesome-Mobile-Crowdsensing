"""Pair learned flight controllers at a common rollout index."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from mcs.train import write_json


def rows(root):
    config = json.loads((root / "results.json").read_text())
    with (root / "episodes.csv").open() as stream:
        records = [row for row in csv.DictReader(stream) if row["policy"] == "trained"]
    trials = {}
    for group in ("nominal", "preflight", "local"):
        selected = [r for r in records if r["group"] == group]
        if [int(r["trial"]) for r in selected] != list(range(config["episodes"])):
            raise ValueError("Missing or reordered episodes. Use --local-check for both evaluations.")
        trials[group] = {
            k: np.array([float(r[k]) for r in selected])
            for k in ("dcr", "fairness", "hit", "rejected", "changed", "turned", "stopped")
        }
    return config, trials


def compare(base, guard, compare_scales=False):
    c0, baseline = rows(base)
    c1, guarded = rows(guard)
    if any(c0[k] != c1[k] for k in ("city", "episodes", "seed")):
        raise ValueError("Both runs must use the same map, episodes and seed")
    if c0["flight_scale"] != c1["flight_scale"] and not compare_scales:
        raise ValueError(
            "Different flight scales. Use --compare-scales for a joint policy and scale contrast."
        )
    out = {
        "city": c0["city"],
        "episodes": c0["episodes"],
        "seed": c0["seed"],
        "original": c0["sha256"],
        "checked": c1["sha256"],
    }
    cases = {
        "training_nominal": (baseline["nominal"], guarded["nominal"]),
        "training_checked": (baseline["preflight"], guarded["preflight"]),
        "local_original": (baseline["preflight"], baseline["local"]),
        "local_checked": (guarded["preflight"], guarded["local"]),
    }
    if compare_scales:
        out["flight_scales"] = [c0["flight_scale"], c1["flight_scale"]]
        cases["deployment"] = (baseline["local"], guarded["local"])
    for label, (before, after) in cases.items():
        out[label] = {}
        for k in before:
            delta = after[k] - before[k]
            out[label][k] = {
                "before": float(before[k].mean()),
                "after": float(after[k].mean()),
                "change": float(delta.mean()),
                "paired_se": float(delta.std(ddof=1) / np.sqrt(len(delta))),
            }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("checked", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--compare-scales", action="store_true")
    a = p.parse_args()
    write_json(a.out, compare(a.original, a.checked, a.compare_scales))
