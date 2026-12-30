"""Finite deterministic schedules, fixed validation trials and restart checkpoints."""

import csv
import json
from dataclasses import asdict
from time import perf_counter

import jax
import jax.numpy as j
import numpy as np

from mcs.episode import paired_keys
from mcs.train import digest, load, save, write_json

from . import learn, rollout, world


def run(cfg, out, resume=False, until=None):
    stop = cfg.updates if until is None else until
    if cfg.routed == 2 and cfg.shaping != 1.:
        raise ValueError("The cost-aware variant has a fixed training reward")
    if not 1 <= stop <= cfg.updates:
        raise ValueError("Stopping point must lie inside the training schedule")
    tasks = world.scenarios(cfg.routed)
    state, update = learn.build(cfg, tasks)
    ids = j.repeat(j.array([14, 15]), cfg.validation)
    val_tasks = learn.indexed(tasks, ids)
    val_keys = paired_keys(80317, len(ids))
    validate = rollout.evaluator("routed" if cfg.routed else "learned")
    key = jax.random.key(cfg.seed + 1024)
    out.mkdir(parents=True, exist_ok=resume)
    cfg_path, log = out / "config.json", out / "validation.csv"
    latest, best = out / "last.npz", out / "best.npz"
    metadata = {
        "training": asdict(cfg),
        "validation_seed": 80317,
        "validation_tasks": [15, 16],
        "tasks_sha256": world.CHECKSUM,
    }
    start, elapsed, best_score, rows = 0, 0.0, -np.inf, []
    if resume:
        if json.loads(cfg_path.read_text()) != metadata:
            raise ValueError("Incompatible training schedule")
        state = load(latest, state)
        with np.load(latest, allow_pickle=False) as old:
            start = int(old["step"]) + 1
            elapsed = float(old["train_s"])
            best_score = float(old["score"])
        with log.open() as f:
            rows = [x for x in csv.DictReader(f) if int(x["step"]) < start]
        if start > stop:
            raise ValueError("No remaining updates")
    else:
        write_json(cfg_path, metadata)
    tick = perf_counter()
    update.lower(state, key, 0).compile()
    validate.lower(state[0], val_tasks, val_keys).compile()
    compile_s = perf_counter() - tick
    print(jax.devices()[0], out, f"compile {compile_s:.2f}s")
    for i in range(start, stop + 1):
        stats = {
            "critic": 0.0,
            "actor": 0.0,
            "logratio": 0.0,
            "pixel": 0.0,
            "entropy": 0.0,
            "reward": 0.0,
        }
        if i:
            tick = perf_counter()
            state, stats = update(state, jax.random.fold_in(key, i), i - 1)
            jax.block_until_ready(stats)
            elapsed += perf_counter() - tick
        if i % cfg.every == 0 or i == cfg.updates:
            scores = jax.device_get(validate(state[0], val_tasks, val_keys))
            row = {"step": i, "frames": i * cfg.batch * cfg.unroll}
            row.update({"train_" + k: float(v) for k, v in stats.items()})
            row.update({k: float(v.mean(dtype=np.float64)) for k, v in scores.items()})
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(row)
            # Compare trained models to the initial policy explicitly in the
            # routed-2 experiment. The first pilot selected initialization.
            if row["efficiency"] > best_score and (cfg.routed != 2 or i):
                best_score = row["efficiency"]
                save(best, state[0], step=i, score=best_score)
            rows.append(row)
            with log.with_suffix(".tmp").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            log.with_suffix(".tmp").replace(log)
            print(
                f"{i:5d} efficiency {row['efficiency']:.5f} collected {row['collection']:.1%} fair {row['fair']:.3f} H {row['train_entropy']:.3f} t {elapsed:.1f}s"
            )
        if i % cfg.every == 0 or i == stop:
            save(latest, state, step=i, score=best_score, train_s=elapsed)
    write_json(
        out / "timing.json",
        {
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "train_s": elapsed,
            "compile_s": compile_s,
            "step": stop,
            "frames": stop * cfg.batch * cfg.unroll,
            "best_score": best_score,
            "best_sha256": digest(best),
        },
    )
