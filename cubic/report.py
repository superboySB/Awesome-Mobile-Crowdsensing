"""Pair each method on the same demands and the same standard Gaussian draws."""

import csv
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.train import digest, load, write_json

from .env import A, T, crossing
from .model import compress, init, memory, policy

METHODS = ("hold", "random", "gradient", "no-memory", "trained")
SEED = 619901


def gradient(obs, noise):
    """Local ascent on the visible volume field, repelled by occupied pixels."""
    volume, dock, _, battery, wall = j.moveaxis(obs, -1, 0)
    offset = j.moveaxis(j.indices((20, 20)), 0, -1) - 10
    low = battery[:, :, 10, 10] < 10.0
    field = volume + 2 * wall + 100 * dock * low[..., None, None]
    direction = j.einsum("baxy,xyd->bad", field, offset)
    strength = j.linalg.norm(direction, axis=-1, keepdims=True)
    return direction / j.maximum(strength, 80.0) + 0.45 * noise


def preflight(w, s, cmd):
    """Map-assisted deployment only. Reject a segment before executing it."""
    length = j.linalg.norm(cmd, axis=-1)
    delta = cmd * (100 / j.maximum(length, 2**0.5))[:, None]
    end = s.xy + delta
    outside = ((end < 0) | (end >= w.size)).any(-1)
    blocked = (outside | crossing(s.xy, end, *w.edges)) & (s.energy > 1e-5) & ~s.complete
    return j.where(blocked[:, None], 0.0, cmd), blocked


def simulate(w, method, scale):
    def one_batch(p, keys, variation, guard=False):
        keys = jax.vmap(lambda key: jax.random.split(key, 2))(keys)
        start = jax.vmap(lambda key: w.reset(key, variation))(keys[:, 0])
        eps = jax.vmap(lambda key: jax.random.normal(key, (T, A, 2)))(keys[:, 1]).swapaxes(0, 1)

        def step(carry, white):
            s, h, interventions = carry
            if method in ("trained", "no-memory"):
                image, loc = jax.vmap(w.observe)(s)
                h, (mu, _) = policy(p, h, (compress(image), loc))
                if method == "no-memory":
                    h = j.zeros_like(h)
                raw = mu + j.exp(j.tanh(p["logstd"])) * white
            elif method == "hold":
                raw = j.zeros_like(white)
            elif method == "random":
                raw = j.exp(j.tanh(-0.55)) * white
            elif method == "gradient":
                raw = gradient(jax.vmap(w.observe)(s)[0], white)
            cmd = raw * scale
            checked, blocked = jax.vmap(lambda state, a: preflight(w, state, a))(s, cmd)
            overrides = j.where(guard, blocked.sum(1), 0)
            nxt, _, take = jax.vmap(w.step)(s, j.where(guard, checked, cmd))
            # Save a single demonstration. Keep the on-device buffer small.
            record = (
                nxt.xy[0],
                nxt.energy[0],
                nxt.remaining[0],
                nxt.human[0],
                take[0],
                nxt.hits[0],
                nxt.charged[0],
            )
            return (nxt, h, interventions + overrides), record

        (end, _, rejected), trace = jax.lax.scan(
            step, (start, memory(len(keys)), j.zeros(len(keys), j.int32)), eps
        )
        return dict(jax.vmap(w.summary)(end), rejected=rejected), trace

    return jax.jit(one_batch)


def evaluate(w, args):
    path = Path(args.out)
    if args.episodes < 2:
        raise ValueError("Need at least two episodes for paired uncertainty")
    with np.load(args.model, allow_pickle=False) as z:
        if str(z["city"]) != w.name:
            raise ValueError("The checkpoint was trained on another map")
        scale = float(z["flight_scale"])
    p = load(args.model, init(0))
    path.mkdir(parents=True, exist_ok=False)
    n = args.episodes
    summary = {
        "city": w.name,
        "device": jax.devices()[0].device_kind,
        "seed": SEED,
        "episodes": n,
        "variation": args.variation,
        "flight_scale": scale,
        "sha256": digest(args.model),
    }
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.key(SEED), i))(j.arange(n))
    rows = []
    tapes = {}
    for method in METHODS:
        run = simulate(w, method, scale)
        for group, variation in (("nominal", 0.0), ("jitter", args.variation), ("preflight", 0.0)):
            for i in range(0, n, 16):
                stats, trace = jax.device_get(run(p, keys[i : i + 16], variation, group == "preflight"))
                if group == "nominal" and i == 0:
                    tapes[method] = trace
                if group == "preflight" and i == 0 and method == "trained":
                    tapes["trained + preflight"] = trace
                for k in range(len(stats["dcr"])):
                    info = {name: float(v[k]) for name, v in stats.items()}
                    rows.append(dict(group=group, trial=i + k, policy=method, **info))
            means = {name: float(np.mean([r[name] for r in rows[-n:]])) for name in stats}
            summary.setdefault(group, {})[method] = means
            print(
                group,
                method,
                f"dcr {means['dcr']:.2%} fair {means['fairness']:.3f} hit {means['hit']:.1f}",
                flush=True,
            )
    for group in ("nominal", "jitter", "preflight"):
        table = np.array([r["dcr"] for r in rows if r["group"] == group]).reshape(len(METHODS), n)
        for method, diff in zip(METHODS[:-1], table[-1] - table[:-1], strict=True):
            summary[group][method].update(
                dcr_gain=float(diff.mean()),
                paired_se=float(diff.std(ddof=1) / n**0.5),
                wins_trained=int((diff > 0).sum()),
            )
    write_json(path / "results.json", summary)
    with (path / "episodes.csv").open("w") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    from .plots import draw

    draw(path, w, tapes, Path(args.model).with_name("curve.csv"))
