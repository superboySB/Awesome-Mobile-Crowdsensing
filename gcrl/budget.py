"""Compare an additional checkpoint at a fixed, previously selected search budget."""

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.episode import paired_keys
from mcs.train import digest, write_json

from . import plan, report
from .data import traces


def compare(reference, challenger, destination):
    w, _, params, _ = report.restore(challenger)
    original, _, _, _ = report.restore(reference)
    summary = json.loads((reference / "summary.json").read_text())
    if w.c != original.c or summary["sha256"] != digest(reference / "best.npz"):
        raise ValueError("Reference task or checkpoint differs")
    planner = summary["planner"]
    keys = paired_keys(summary["seed"], summary["pairs"])
    xy = j.array(traces(w.site, "test"))

    def trial(p, k):
        return plan.episode(
            w,
            p,
            xy,
            k,
            1.0,
            0.0,
            planner["depth"],
            planner["width"],
            planner["rank_bonus"],
            "gcrl",
            tape=True,
        )

    run = jax.jit(jax.vmap(trial, (None, 0)))
    new = np.concatenate(
        [np.asarray(run(params, keys[i : i + 8])[0]["aoi"], np.float64) for i in range(0, len(keys), 8)]
    )
    with (reference / "episodes.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    result = {
        "planner": planner,
        "pairs": len(keys),
        "seed": summary["seed"],
        "reference_sha256": summary["sha256"],
        "sha256": digest(challenger / "best.npz"),
        "challenger_aoi": float(new.mean()),
        "episodes": new.tolist(),
    }
    for method in ("beam", "gcrl"):
        ref = [r for r in rows if r["method"] == method]
        if [int(r["index"]) for r in ref] != list(range(len(keys))):
            raise ValueError(f"Unpaired {method} examples")
        delta = new - np.array([float(r["aoi"]) for r in ref])
        result["minus_" + method] = {
            "difference": float(delta.mean()),
            "paired_se": float(delta.std(ddof=1) / np.sqrt(len(keys))),
            "better": int((delta < 0).sum()),
            "worse": int((delta > 0).sum()),
        }
    write_json(destination, result)
    print(result["challenger_aoi"], result["minus_beam"], result["minus_gcrl"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("challenger", type=Path)
    p.add_argument("destination", type=Path)
    compare(**vars(p.parse_args()))
