"""Paired evaluation on previously unseen task draws."""

import csv
import json
from pathlib import Path

import jax
import numpy as np

from mcs.episode import paired_keys
from mcs.train import digest, load, write_json

from . import ppo
from .game import Game, Scenario
from .train import VALIDATION_SEED

TEST_BATCH = 128


def summarize(values, reference):
    row = {name: float(v.mean(dtype=np.float64)) for name, v in values.items()}
    delta = values["vehicle"].astype(float) - reference
    row.update(
        delta=float(delta.mean()),
        win=float((delta > 0).mean()),
        paired_se=float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else None,
    )
    return row


def _restore(path, template):
    model = path / "best.npz"
    sha = digest(model)
    if sha != json.loads((path / "timing.json").read_text())["sha256"]:
        raise ValueError(f"Unexpected checkpoint digest in {path}")
    with np.load(model, allow_pickle=False) as data:
        provenance = {"sha256": sha, "step": int(data["step"])}
    return load(model, template), provenance


def _paired(game, method):
    def run(params, key):
        tape = ppo.rollout(game, params, key, method)
        return ppo.metrics(tape), tape[1].energy.mean(-1), tape[2].mean(0)

    return jax.jit(jax.vmap(run, (None, 0)))


def report(run, out, seed, count, comparisons=()):
    if seed == VALIDATION_SEED or not 1 <= count:
        raise ValueError("Use a positive episode count and keep validation seed 80317 separate")
    config = json.loads((run / "config.json").read_text())
    game = Game(Scenario(**config["scenario"]))
    np.testing.assert_array_equal(np.asarray(game.graph), config["relationship"])

    def template_for(cfg):
        return ppo.initialize(cfg["seed"], game.c.users, cfg.get("pacing", 0))

    template = template_for(config["training"])
    params, primary = _restore(run, template)
    models = {"ippo": primary}
    methods = {
        "random": ("random", None),
        "minimum": ("minimum", None),
        "reply": ("reply", None),
        "initial": ("sample", template),
        "mode": ("mode", params),
        "ippo": ("sample", params),
    }
    for spec in comparisons:
        label, path = spec.split("=", 1)
        if not label.isidentifier() or label in methods:
            raise ValueError(f"Expected a unique method name: {label}")
        source = json.loads((Path(path) / "config.json").read_text())
        actor, models[label] = _restore(Path(path), template_for(source["training"]))
        methods[label] = ("sample", actor)
    keys = paired_keys(seed, count)
    scores, energy, traces, functions = {}, {}, {}, {}
    meta = {
        "seed": seed,
        "count": count,
        "scenario": config["scenario"],
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "models": models,
        "reference": "reply",
        "methods": {},
    }
    out.mkdir(parents=True, exist_ok=True)
    for label, (method, actor) in methods.items():
        if method not in functions:
            functions[method] = _paired(game, method)
        groups = [
            jax.device_get(functions[method](actor, keys[i : i + TEST_BATCH]))
            for i in range(0, count, TEST_BATCH)
        ]
        values, battery, users = jax.tree.map(lambda *chunks: np.concatenate(chunks), *groups)
        if not np.isfinite(list(values.values())).all():
            raise FloatingPointError(label)
        scores[label] = values
        energy[label] = np.r_[50, battery.mean(0, dtype=float)]
        task, state, reward, stats = jax.device_get(ppo.rollout(game, actor, keys[0], method))
        traces[label] = {
            "task": task.tolist(),
            "energy": state.energy.tolist(),
            "effort": state.previous.tolist(),
            "reward": reward.tolist(),
            "server": stats["server"].tolist(),
        }
        np.testing.assert_allclose(reward.mean(), values["vehicle"][0], atol=1e-5)
        meta["methods"][label] = {"per_vehicle": users.mean(0, dtype=float).tolist()}
    for name, values in scores.items():
        row = summarize(values, scores["reply"]["vehicle"])
        meta["methods"][name].update(row)
        print(
            f"{name:15}  vehicle {row['vehicle']:.5f}  completion {row['completion']:.2%}  "
            f"server {row['server']:.3f}  delta {row['delta']:+.5f} ± {row['paired_se']}"
        )
    write_json(out / "summary.json", meta)
    with (out / "episodes.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["method", "episode", *scores["ippo"]])
        for name, values in scores.items():
            writer.writerows((name, i, *row) for i, row in enumerate(zip(*values.values(), strict=True)))
    with (out / "energy.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["round", *methods])
        writer.writerows((i, *row) for i, row in enumerate(zip(*energy.values(), strict=True)))
    from .view import render

    render(out, run / "validation.csv", meta, energy, traces, game)
