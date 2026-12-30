"""Validation-selected policies, deterministic block keys and full optimizer restart."""

import csv
import json
from dataclasses import asdict, replace
from time import perf_counter

import jax
import numpy as np

from mcs.episode import paired_keys
from mcs.train import digest, load, save, write_json

from . import learn, rollout
from .scene import HORIZON


def train(game, cfg, out, resume=False, until=None):
    stop = cfg.blocks if until is None else until
    if not 1 <= stop <= cfg.blocks:
        raise ValueError("Requested stopping point is outside the schedule")
    state, update = learn.build(game, cfg)
    evaluator = rollout.evaluator(game, cfg.heads)
    checks = (
        [
            rollout.evaluator(
                type(game)(replace(game.c, terrain_seed=game.c.terrain_seed + i)), cfg.heads
            )
            for i in (101, 102, 103)
        ]
        if cfg.layouts > 1
        else []
    )
    keys = paired_keys(80317, cfg.validation)
    key = jax.random.key(cfg.seed + 1024)
    out.mkdir(parents=True, exist_ok=resume)
    metadata = out / "config.json"
    path, best, latest = out / "validation.csv", out / "best.npz", out / "last.npz"
    config = {"scene": asdict(game.c), "training": asdict(cfg), "validation_seed": 80317}
    start, score, elapsed, rows = 0, -np.inf, 0.0, []
    if resume:
        if json.loads(metadata.read_text()) != config:
            raise ValueError("Cannot resume a different configuration")
        state = load(latest, state)
        with np.load(latest, allow_pickle=False) as prev:
            start = int(prev["step"]) + 1
            score, elapsed = float(prev["score"]), float(prev["train_s"])
        with path.open() as f:
            rows = [row for row in csv.DictReader(f) if int(row["block"]) < start]
        if start > stop:
            raise ValueError("No remaining blocks")
    else:
        write_json(metadata, config)
    tick = perf_counter()
    update.lower(state, key).compile()
    evaluator.lower(state[0], keys).compile()
    compiled = perf_counter() - tick
    print(jax.devices()[0], out, f"compile {compiled:.2f}s")
    for i in range(start, stop + 1):
        stats = {"drift": 0.0, "entropy": 0.0, "pixel": 0.0, "policy": 0.0, "reward": 0.0, "value": 0.0}
        if i:
            tick = perf_counter()
            state, stats = update(state, jax.random.fold_in(key, i))
            jax.block_until_ready(stats)
            elapsed += perf_counter() - tick
        if i % cfg.every == 0 or i == cfg.blocks:
            scores = jax.device_get(evaluator(state[0], keys))
            row = {"block": i, "frames": i * cfg.batch * HORIZON, "updates": i * cfg.slots * cfg.visits}
            row.update({"train_" + k: float(v) for k, v in stats.items()})
            row.update({k: float(v.mean(dtype=np.float64)) for k, v in scores.items()})
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(row)
            selection = row["efficiency"]
            if checks:
                row["novel"] = float(
                    np.mean([float(check(state[0], keys)["efficiency"].mean()) for check in checks])
                )
                selection = 0.5 * (selection + row["novel"])
                row["selection"] = selection
            if selection > score:
                score = selection
                save(best, state[0], step=i, score=score)
            rows.append(row)
            with path.with_suffix(".tmp").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            path.with_suffix(".tmp").replace(path)
            print(
                f"{i:4d} efficiency {row['efficiency']:.4f} collection {row['collection']:.2%} H {row['train_entropy']:.3f} {elapsed:.1f}s"
            )
        if i % cfg.every == 0 or i == stop:
            save(latest, state, step=i, score=score, train_s=elapsed)
    write_json(
        out / "timing.json",
        {
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "train_s": elapsed,
            "compile_s": compiled,
            "block": stop,
            "best_score": score,
            "best_sha256": digest(best),
        },
    )
