import argparse
import csv
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax

from mcs.train import digest, load, save, write_json

from .model import init, rank

METRICS = ["hit1", "hit5", "hit10", "mrr", "candidate_recall", "area1", "area5"]


def data(part):
    with np.load("runs/stockholm.npz", allow_pickle=False) as db:
        mask = db["part"] == part
        batch = tuple(
            j.array(db[k][mask], j.int32) for k in ("hist", "size", "days", "hour", "place", "cell")
        )
        return batch, j.array(db["centers"]), j.array(db["freq"])


def loss(p, batch, centers, freq):
    *x, label, cell = batch
    logits, ids, map_logits = rank(p, x, centers, freq)
    target = (ids == label[:, None]) & (logits > -1e5)
    ce = -(target * jax.nn.log_softmax(logits)).sum() / j.maximum(target.sum(), 1)
    local = optax.softmax_cross_entropy_with_integer_labels(map_logits, cell).mean()
    return ce + 0.35 * local


def scores(p, batch, centers, freq, mode):
    *x, label, cell = batch
    raw, ids, regions = rank(p, x, centers, freq, mode)
    valid = (ids == label[:, None]) & (raw > -1e5)
    logits = raw.astype(j.float32)
    if mode in ("frequent", "recent"):
        # Break ties by training popularity then candidate order.
        logits += j.linspace(1e-3, 0, raw.shape[-1])
    ref = j.where(valid, logits, -1e8).max(-1)
    position = 1 + (logits > ref[:, None]).sum(-1)
    ok = valid.any(-1)
    local = j.full_like(position, 1_000_000)
    if regions is not None:
        local = 1 + (regions > regions[j.arange(len(cell)), cell, None]).sum(-1)
    return j.stack(
        (position <= 1, position <= 5, position <= 10, ok / position, ok, local <= 1, local <= 5), axis=1
    )


def evaluate(state, d, mode):
    batch, centers, freq = d
    measure = jax.jit(lambda p, b: scores(p, b, centers, freq, mode))
    result = []
    for start in range(0, len(batch[0]), 128):
        idx = np.arange(start, start + 128)
        rows = np.asarray(measure(state, tuple(t[idx % len(t)] for t in batch)))
        result.append(rows[idx < len(batch[0])])
    return np.concatenate(result)


def fit(a):
    tr, centers, freq = data(0)
    valid, _, _ = data(1)
    valid = tuple(t[::10][:1792] for t in valid)

    @jax.jit
    def check(p):
        pieces = jax.tree.map(lambda x: x.reshape((14, 128, *x.shape[1:])), valid)
        return jax.lax.map(lambda x: scores(p, x, centers, freq, "full"), pieces).mean((0, 1))

    opt = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(0.003, a.steps, 0.1))
    )
    p = init(a.seed)
    state = p, opt.init(p)

    @jax.jit
    def update(state, key):
        p, os = state
        idx = jax.random.randint(key, (a.batch,), 0, len(tr[0]))
        batch = tuple(t[idx] for t in tr)
        value, g = jax.value_and_grad(loss)(p, batch, centers, freq)
        delta, os = opt.update(g, os, p)
        return (optax.apply_updates(p, delta), os), value

    tic = time.perf_counter()
    best = -1
    with (a.out / "curve.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["step", *METRICS, "loss", "seconds"])
        for i in range(a.steps + 1):
            value = 0.0
            if i:
                state, value = update(state, jax.random.fold_in(jax.random.key(a.seed + 1), i))
            if i % 200 and i != a.steps:
                continue
            row = np.asarray(check(state[0]))
            seconds = time.perf_counter() - tic
            if not np.isfinite([*row, float(value)]).all():
                raise ValueError(i)
            if row[3] > best:
                save(a.out / "best.npz", state[0], step=i, score=row[3])
                best = row[3]
            print(i, row.round(4), round(seconds, 1), flush=True)
            writer.writerow([i, *row, float(value), seconds])
            f.flush()
    write_json(
        a.out / "config.json",
        {
            "seed": a.seed,
            "steps": a.steps,
            "batch": a.batch,
            "seconds": seconds,
            "device": jax.devices()[0].device_kind,
            "sha256": digest(a.out / "best.npz"),
        },
    )


def test(a):
    params = load(a.checkpoint, init(0))
    d = data(2)
    metrics = {}
    for mode in ("full", "no-area", "no-memory", "closed", "recent", "frequent"):
        rows = evaluate(params, d, mode)
        info = dict(zip(METRICS, rows.astype(float).mean(0).tolist()))
        if mode in ("recent", "frequent"):
            del info["area1"], info["area5"]
        metrics[mode] = info
        print(mode, info, flush=True)
    write_json(a.out / "results.json", metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "test"])
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--checkpoint", type=Path, default=Path("experiments/location/best.npz"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    (fit if a.command == "train" else test)(a)
