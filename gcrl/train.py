"""Restartable campus training and validation on a disjoint block of time."""

import csv
import json
from dataclasses import asdict
from time import perf_counter

import jax
import jax.numpy as j
import numpy as np

from mcs.episode import paired_keys
from mcs.train import digest, load, save, write_json

from . import learn, plan
from .data import traces


def train(w, cfg, out, resume=False, until=None):
    stop = until or cfg.cycles
    if not 1 <= stop <= cfg.cycles:
        raise ValueError("Stopping point outside of schedule")
    state, update = learn.build(w, cfg, j.array(traces(w.site, "train")))
    xy = j.array(traces(w.site, "validation"))
    valkeys = paired_keys(80317, cfg.validation)

    @jax.jit
    def evaluate(p):
        vals = jax.vmap(
            lambda key: plan.episode(w, p, xy, key, 1.0, 0.0, cfg.depth, cfg.width, cfg.rank_bonus)
        )(valkeys)
        return jax.tree.map(j.mean, vals)

    out.mkdir(parents=True, exist_ok=resume)
    metadata = out / "config.json"
    latest, best, path = out / "last.npz", out / "best.npz", out / "validation.csv"
    config = {
        "world": asdict(w.c),
        "training": asdict(cfg),
        "sha256": w.site.checksum,
        "validation_seed": 80317,
    }
    best_score, elapsed, rows, start = np.inf, 0.0, [], 0
    if resume:
        if json.loads(metadata.read_text()) != config:
            raise ValueError("Configuration mismatch")
        state = load(latest, state)
        with np.load(latest, allow_pickle=False) as old:
            start, best_score, elapsed = int(old["step"]) + 1, float(old["score"]), float(old["train_s"])
        if start > stop:
            raise ValueError("No remaining cycles")
        with path.open() as f:
            rows = [r for r in csv.DictReader(f) if int(r["cycle"]) < start]
    else:
        write_json(metadata, config)
    key = jax.random.key(cfg.seed + 1024)
    tick = perf_counter()
    update.lower(state, key, 1).compile()
    evaluate.lower(state[0]).compile()
    compile_s = perf_counter() - tick
    print(w.c, jax.devices()[0], f"compile {compile_s:.2f}s")
    for i in range(start, stop + 1):
        terms = {"td": 0.0, "motion": 0.0, "train_aoi": 0.0, "epsilon": 1.0}
        if i:
            tick = perf_counter()
            state, terms = update(state, jax.random.fold_in(key, i), i)
            jax.block_until_ready(terms)
            elapsed += perf_counter() - tick
        if i % cfg.every == 0 or i == cfg.cycles:
            row = {"cycle": i, "grad_steps": i * cfg.updates}
            row.update({k: float(v) for k, v in {**terms, **evaluate(state[0])}.items()})
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(row)
            if row["aoi"] < best_score:
                best_score = row["aoi"]
                save(best, state[0], step=i, score=best_score)
            rows.append(row)
            with path.with_suffix(".tmp").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            path.with_suffix(".tmp").replace(path)
            print(
                f"{i:4d} validation AoI {row['aoi']:.3f} train {row['train_aoi']:.3f} TD {row['td']:.3f} p {row['motion']:.4f} {elapsed:.1f}s"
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
            "cycles": stop,
            "episodes": stop * cfg.batch,
            "best_aoi": best_score,
            "best_sha256": digest(best),
        },
    )
