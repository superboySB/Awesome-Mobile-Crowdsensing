"""Paired test worlds, one observation per scenario and method."""

import csv
import time
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np

from . import episode, replay, train


def policies(specs, peers=False):
    for spec in specs:
        if "=" in spec:
            label, checkpoint = spec.split("=", 1)
            yield label, "learned", train.load(checkpoint, peers=peers), train.digest(checkpoint)
        elif spec in ("hold", "greedy", "random"):
            yield spec, spec, None, None
        else:
            raise ValueError("Use random, hold, greedy or label=checkpoint.npz")


def paired(world, specs, output, seed=350471, count=256, playback=False):
    if count < 1 or seed == 80317:
        raise ValueError("Use a positive sample count and keep validation seed 80317 separate")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    keys = episode.paired_keys(seed, count)
    methods, common, rows, runs = {}, {}, [], []
    for label, method, params, digest in policies(specs, peers=world.c.peers):
        if not label or label in methods:
            raise ValueError("Each method needs a distinct non-empty name")
        if method not in common:
            common[method] = jax.jit(jax.vmap(episode.evaluate(world, method), (None, 0)))
        fn = common[method]
        fn.lower(params, keys).compile()
        tic = time.perf_counter()
        result = jax.device_get(fn(params, keys))
        elapsed = time.perf_counter() - tic
        if not np.isfinite(list(result.values())).all():
            raise FloatingPointError(label)
        for i in range(count):
            rows.append(dict(method=label, index=i, **{k: float(x[i]) for k, x in result.items()}))
        stats = {k: float(v.astype(float).mean()) for k, v in result.items()}
        stats.update(sha256=digest, wall_s=elapsed, steps_per_second=count * world.c.horizon / elapsed)
        if methods:
            baseline = specs[0].split("=")[0]
            delta = result["score"] - np.array([r["score"] for r in rows[:count]])
            stats.update(
                reference=baseline,
                paired_delta=float(delta.mean()),
                win_rate=float(np.mean(delta > 0)),
                paired_se=float(delta.std(ddof=1) / np.sqrt(count)) if count > 1 else None,
            )
        print(
            f"{label:24} | AoI {stats['aoi']:.3f} | response {stats['response']:.1%} | "
            f"delay {stats['delay']:.2f} | {stats['energy']:.1f} kJ | score {stats['score']:.3f}"
        )
        methods[label] = stats
        if playback:
            trace_fn = jax.jit(episode.evaluate(world, method, trace=True))
            _, tape = jax.device_get(trace_fn(params, keys[0]))
            runs.append(replay.from_trace(world, label, tape))
    train.write_json(
        out / "summary.json",
        {
            "world": asdict(world.c),
            "seed": seed,
            "count": count,
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "methods": methods,
        },
    )
    with (out / "episodes.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if playback:
        replay.render(runs, out / "replay.html")
    return methods
