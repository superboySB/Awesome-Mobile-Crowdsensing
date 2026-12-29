"""Deterministic episode keys, full optimizer restart and held-out selection."""

import csv
import json
import time
from dataclasses import asdict

import jax
import numpy as np

from mcs.episode import paired_keys
from mcs.train import digest, load, save, write_json

from . import ppo

VALIDATION_SEED = 80317


def train(game, cfg, out, resume=False, until=None):
    stop = cfg.updates if until is None else until
    if not 1 <= stop <= cfg.updates:
        raise ValueError("Invalid stopping point")
    out.mkdir(parents=True, exist_ok=resume)
    config = {
        "scenario": asdict(game.c),
        "training": asdict(cfg),
        "validation_seed": VALIDATION_SEED,
        "relationship": game.graph.tolist(),
    }
    metadata = out / "config.json"
    latest, best_model = out / "last.npz", out / "best.npz"
    history = out / "validation.csv"
    key = jax.random.fold_in(jax.random.key(cfg.seed), 1001)
    val_keys = paired_keys(VALIDATION_SEED, cfg.validation)
    state, update = ppo.build(game, cfg)
    evaluate = ppo.evaluate(game, "sample")
    start, best, train_time, rows = 0, -np.inf, 0.0, []
    if resume:
        if config != json.loads(metadata.read_text()):
            raise ValueError("Resume requires identical settings")
        with np.load(latest, allow_pickle=False) as saved:
            start, best = int(saved["step"]) + 1, float(saved["score"])
            train_time = float(saved["train_s"])
        if start > stop:
            raise ValueError("No remaining updates")
        state = load(latest, state)
        with history.open() as f:
            rows = [r for r in csv.DictReader(f) if int(r["step"]) < start]
    else:
        write_json(metadata, config)
    tic = time.perf_counter()
    update.lower(state, key).compile()
    evaluate.lower(state[0], val_keys).compile()
    compilation = time.perf_counter() - tic
    print(jax.devices()[0], "compile seconds", round(compilation, 2))
    for i in range(start, stop + 1):
        terms = {name: 0.0 for name in ("train_vehicle", "entropy", "policy_loss", "value_loss")}
        if i:
            tic = time.perf_counter()
            state, terms = update(state, jax.random.fold_in(key, i))
            jax.block_until_ready(terms)
            train_time += time.perf_counter() - tic
        if i % cfg.every == 0 or i == cfg.updates:
            scores = jax.device_get(evaluate(state[0], val_keys))
            values = {k: float(v.mean(dtype=np.float64)) for k, v in scores.items()}
            values.update({k: float(v) for k, v in terms.items()})
            if not np.isfinite(list(values.values())).all():
                raise FloatingPointError(values)
            values["selection"] = values["vehicle"] + cfg.quality_bonus * values["server"] / game.c.users
            if values["selection"] > best:
                best = values["selection"]
                save(best_model, state[0], step=i, score=best)
            rows.append(dict(step=i, rounds=i * cfg.batch * game.c.rounds, **values))
            with history.with_suffix(".tmp").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            history.with_suffix(".tmp").replace(history)
            print(
                f"{i:5}  reward {values['vehicle']:.4f}  completed {values['completion']:.2%}  "
                f"server {values['server']:.3f}  train {train_time:.2f}s"
            )
        if i % cfg.every == 0 or i == stop:
            save(latest, state, step=i, score=best, train_s=train_time)
    with np.load(best_model, allow_pickle=False) as model:
        device = jax.devices()[0]
        write_json(
            out / "timing.json",
            {
                "device": device.device_kind,
                "jax": jax.__version__,
                "compile_s": compilation,
                "train_s": train_time,
                "rounds": stop * cfg.batch * game.c.rounds,
                "jax_peak_bytes": (device.memory_stats() or {}).get("peak_bytes_in_use"),
                "best_update": int(model["step"]),
                "best_validation": best,
                "sha256": digest(best_model),
            },
        )
