"""Recompute and validate all five vehicles' two-floor collection decisions."""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.train import digest
from mcs.verify import MODEL, write

from . import data, scene
from .env import A, P, T, World
from .report import SEED, read
from .train import deploy

REFERENCE = Path("release/indoor/full/best.npz")


def record(w):
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.key(SEED), i))(j.arange(16))
    first = w.reset(jax.random.split(keys[0])[0]).initial
    samples = {}
    summary = {}
    for name, path in [("trained", MODEL), ("reference", REFERENCE)]:
        if digest(path) != json.loads(path.with_name("timing.json").read_text())["sha256"]:
            raise ValueError("Wrong indoor checkpoint")
        p, prior = read(path)
        scores, samples[name] = jax.device_get(deploy(w, "trained", prior, True)(p, keys, 5.0))
        summary[name] = {k: float(v[0]) for k, v in scores.items()}
    return scene.timeline(w.start, samples), [first.tolist(), w.init.tolist()], summary


def validate(d):
    assert digest(REFERENCE) == d["comparison_sha256"]
    assert len(d["frames"]) == T + 1 and len(d["poi"]) == 390
    assert d["bridges"] == [list(map(list, b)) for b in data.BRIDGES]
    assert d["lifts"] == data.SHAFTS.tolist()
    assert d["layout"]["source_revision"] == data.REV
    for plate in d["layout"]["plates"]:
        assert data.FILES[plate["source"]] == plate["sha256"]
    nodes = list(map(tuple, d["nodes"]))
    poi = list(map(tuple, d["poi"]))
    jump, served, _, start = data.graph(nodes, poi)
    for name in ("trained", "reference"):
        collected = rides = bridges = 0
        previous = [start] * A
        for i, f in enumerate(d["frames"]):
            assert f["step"] == i and f["period"] == 1 + int(i > P)
            if i in (0, P + 1):
                demand = d["demand"][f["period"] - 1].copy()
            row = f[name]
            if not i:
                assert row["node"] == previous and not row["actions"] and not row["take"]
            else:
                assert len(row["actions"]) == len(row["node"]) == A
                expected = []
                for a, (src, action, dst) in enumerate(
                    zip(previous, row["actions"], row["node"], strict=True)
                ):
                    assert 0 <= action < 28 and jump[src, action] == dst and dst >= 0
                    capacity = 175
                    for site in served[src, action]:
                        if site == len(poi):
                            continue
                        amount = min(capacity, demand[site])
                        if amount:
                            expected.append([a, int(site), int(amount)])
                            demand[site] -= amount
                            capacity -= amount
                            collected += amount
                assert row["take"] == expected
                previous = row["node"]
            rides += sum(a in (25, 26) for a in row["actions"])
            bridges += row["actions"].count(27)
            assert row["rides"] == rides and row["collected"] == collected
        np.testing.assert_allclose(
            d["summary"][name]["collected"], collected / np.sum(d["demand"]), rtol=1e-6
        )
        assert d["summary"][name]["rides"] == rides
        assert d["summary"][name]["bridges"] == bridges


def main(out):
    w = World()
    frames, demand, summary = record(w)
    fields = scene.geometry(w, demand)
    with np.load(MODEL, allow_pickle=False) as a:
        selected = int(a["step"])
    write(
        out,
        "Lift-cost constrained MAPPO + VIME",
        SEED,
        frames,
        scene.player(fields),
        scene.preview(fields, frames, summary),
        **fields,
        comparison_sha256=digest(REFERENCE),
        comparison=str(REFERENCE),
        summary=summary,
        selected=selected,
        training_seed=99,
        trial=0,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
