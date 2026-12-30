"""A compact two-layer gated Transformer-XL with per-aircraft policy and value heads."""

import jax
import jax.numpy as j

from .env import ACTIONS, AGENTS, DT, T

WIDTH, HEADS, LAYERS, MEMORY = 48, 3, 2, 20
FEATURES = 7
HEAD = WIDTH // HEADS


def init(city, seed, deadline=False):
    keys = iter(jax.random.split(jax.random.key(seed), 60))

    def linear(n, m, scale=1.0, batch=()):
        return (jax.random.normal(next(keys), batch + (n, m)) * scale / n**0.5, j.zeros(batch + (m,)))

    def layer():
        return {
            "qkv": linear(WIDTH, 3 * WIDTH),
            "proj": linear(WIDTH, WIDTH),
            "pos": linear(WIDTH, WIDTH),
            "feed": (linear(WIDTH, 64), linear(64, WIDTH)),
            "gate1": (linear(2 * WIDTH, 2 * WIDTH), linear(2 * WIDTH, WIDTH)),
            "gate2": (linear(2 * WIDTH, 2 * WIDTH), linear(2 * WIDTH, WIDTH)),
        }

    n = city.n * 7 + AGENTS * 2 + 1
    actor = {
        "encoder": (linear(n, 96, 2.0), linear(96, WIDTH)),
        "layers": tuple(layer() for _ in range(LAYERS)),
        "uv": j.zeros((2, HEADS, HEAD)),
        "actor": linear(WIDTH, ACTIONS, 0.05, (AGENTS,)),
        "critic": linear(WIDTH, 1, 0.05, (AGENTS,)),
        "choice": linear(WIDTH, FEATURES + 3 * deadline, 0.02),
    }
    aux = {
        "predict": (linear(n, 32), linear(32, 16)),
        "identity": (linear(n - 2 * AGENTS, 32), linear(32, AGENTS)),
    }
    return actor, aux, (linear(n, 32), linear(32, 16))


def observe(w, s, deadline=False):
    """Original local 7 fields per visible queue plus features of candidate moves."""
    dest, mask = w.options(s)
    queued = w.arrived[s.t] - s.done
    age = (DT * s.t - s.last) / (DT * T)
    prev = w.stamps[j.arange(w.n)[:, None], s.done[:, None] + j.arange(3)]
    prev = j.where(j.arange(3) < queued[:, None], j.maximum(prev, 0) / (DT * T), 0.0)
    poi = j.concatenate((w.points / w.size, queued[:, None] / T, age[:, None], prev), -1)
    visible = ((s.pos[:, None] - w.points) ** 2).sum(-1) < 500**2 - 100**2
    peers = ((s.pos[:, None] - s.pos) ** 2).sum(-1) < 500**2 - 100**2
    obs = j.concatenate(
        (
            (s.pos / w.size * peers[..., None]).reshape(AGENTS, -1),
            (poi * visible[..., None]).reshape(AGENTS, -1),
            j.full((AGENTS, 1), s.t / T),
        ),
        -1,
    )
    # Candidate summaries are computed only from PoIs visible *now*. No oracle
    # access to arrivals, unseen PoIs or out-of-range aircraft.
    distance = ((dest[:, :, None] - w.points) ** 2).sum(-1)
    can = (distance < 500**2 - 100**2) & visible[:, None, :] & (queued > 0)
    can &= w.flight[:, None] < DT
    count = can.sum(-1)
    relative = ((dest[:, :, None] - s.pos) ** 2).sum(-1)
    others = peers & ~j.eye(AGENTS, dtype=bool)
    close = j.where(others[:, None], relative, j.inf).min(-1)
    features = j.stack(
        (
            j.log1p(count),
            j.log1p((can * queued).sum(-1) / 10),
            j.log1p((can * age).sum(-1) * 5.0),
            j.exp(-close / 200**2),
            (w.move * s.delta[:, None]).sum(-1) / 400**2,
            j.broadcast_to(w.flight / DT, count.shape),
            j.minimum(dest, w.size - dest).min(-1) / 1000,
        ),
        axis=-1,
    )
    if deadline:
        # Only aircraft and queues within this aircraft's current sensor disk
        # contribute. The clock is time since service, not packet generation.
        # Smoothly raise priority before the strict 100-slot violation.
        urgency = jax.nn.sigmoid((age * T - 75.0) / 12.0) * (w.w / w.w.mean())
        pressure = j.where(can, urgency, 0.0)
        contention = (others.astype(j.float32) @ visible.astype(j.float32))[:, None]
        exclusive = pressure / (1 + contention)
        slack = 1 - w.flight[:, None] / DT
        service = (exclusive * slack / (1 + distance / 300**2)).sum(-1)
        extra = j.stack(
            (
                j.log1p(pressure.sum(-1)),
                j.log1p(service),
                j.log1p((can * queued / (1 + contention)).sum(-1) / 10),
            ),
            -1,
        )
        features = j.concatenate((features, extra), axis=-1)
    return obs, features, mask


def linear(params, x):
    w, b = params
    if w.ndim == 3:
        return j.einsum("...ad,ado->...ao", x, w) + b
    return x @ w + b


def mlp(params, x):
    return linear(params[1], jax.nn.leaky_relu(linear(params[0], x)))


def norm(x):
    x = x - x.mean(-1, keepdims=True)
    return x * jax.lax.rsqrt(j.mean(x * x, -1, keepdims=True) + 1.0e-5)


def gate(params, x, y):
    r, z = j.split(linear(params[0], j.concatenate((x, y), -1)), 2, -1)
    h = j.tanh(linear(params[1], j.concatenate((x * jax.nn.sigmoid(r), y), -1)))
    return x + jax.nn.sigmoid(z - 2.0) * (h - x)


def memory():
    return j.zeros((AGENTS, LAYERS, MEMORY, WIDTH))


def relative():
    angles = j.arange(MEMORY, -1, -1)[:, None] * 10000 ** (-j.arange(0, WIDTH, 2) / WIDTH)
    return j.concatenate((j.sin(angles), j.cos(angles)), -1)


def policy(params, inputs, mem, transformer=True):
    """The leading dimensions are arbitrary. Time only enters through mem."""
    obs, features, mask = inputs
    x = norm(mlp(params["encoder"], obs))
    if transformer:
        cache = []
        u, v = params["uv"]
        for i, layer in enumerate(params["layers"]):
            q = linear((layer["qkv"][0][:, :WIDTH], layer["qkv"][1][:WIDTH]), norm(x))
            # Store input states, not projected keys, so rollout records also
            # support learner-side rescoring after a policy update.
            hist = j.concatenate((mem[..., i, :, :], x[..., None, :]), -2)
            cache.append(hist[..., 1:, :])
            kv = linear((layer["qkv"][0][:, WIDTH:], layer["qkv"][1][WIDTH:]), norm(hist))
            k, val = j.split(kv, 2, -1)
            q = q.reshape(q.shape[:-1] + (HEADS, HEAD))
            k = k.reshape(k.shape[:-1] + (HEADS, HEAD))
            val = val.reshape(val.shape[:-1] + (HEADS, HEAD))
            pos = linear(layer["pos"], relative()).reshape(MEMORY + 1, HEADS, HEAD)
            content = j.einsum("...hd,...thd->...ht", q + u, k)
            offset = j.einsum("...hd,thd->...ht", q + v, pos)
            weights = jax.nn.softmax((content + offset) / HEAD**0.5, -1)
            y = j.einsum("...ht,...thd->...hd", weights, val).reshape(x.shape)
            x = gate(layer["gate1"], x, linear(layer["proj"], y))
            x = gate(layer["gate2"], x, mlp(layer["feed"], norm(x)))
        mem = jax.lax.stop_gradient(j.stack(cache, -3))
    logits = linear(params["actor"], x) + (features * linear(params["choice"], x)[..., None, :]).sum(-1)
    value = 20 * linear(params["critic"], x)[..., 0]
    return j.where(mask, logits, -1e8), value, mem


def auxiliary(params, target, obs):
    error = (mlp(params["predict"], obs) - mlp(target, obs)) ** 2
    logp = jax.nn.log_softmax(mlp(params["identity"], obs[..., 2 * AGENTS :]))
    self_logp = j.diagonal(logp, axis1=-2, axis2=-1)
    coef = j.clip(error.sum(-1) / 0.02, 0.3, 1.0)
    return error.mean() - self_logp.mean(), coef, j.exp(self_logp)
