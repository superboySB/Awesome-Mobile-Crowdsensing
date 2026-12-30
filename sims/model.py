"""Differentiable neural computer with a shared masked sequence encoder."""

from typing import NamedTuple

import jax
import jax.numpy as j
import optax

from .data import CLASSES, NEIGHBORS

HIDDEN = 64
EMBED = 15
SLOTS = 8
SIZE = 8


class State(NamedTuple):
    hidden: jax.Array
    cell: jax.Array
    read: jax.Array
    memory: jax.Array
    usage: jax.Array
    write_weight: jax.Array
    read_weight: jax.Array
    precedence: jax.Array
    links: jax.Array


def blank():
    h = j.zeros(HIDDEN)
    r = j.zeros(SLOTS)
    return State(h, h, j.zeros(SIZE), j.zeros((SLOTS, SIZE)), r, r, r, r, j.zeros((SLOTS, SLOTS)))


def init(seed, adaptive=0):
    stream = iter(jax.random.split(jax.random.key(seed), 16))

    def weights(m, n, gain=1.0):
        return jax.random.normal(next(stream), (m, n)) * (gain / m**0.5)

    def fc(m, n, gain=1.0):
        return weights(m, n, gain), j.zeros(n)

    params = {
        "embedding": weights(CLASSES + 1, EMBED, 2.0),
        "controller": fc(HIDDEN + EMBED + SIZE, HIDDEN * 4),
        "interface": fc(HIDDEN, 4 * SIZE + 8),
        "output": fc(HIDDEN + SIZE, HIDDEN),
        "social": fc(NEIGHBORS * HIDDEN, HIDDEN),
        "decode": fc(HIDDEN, NEIGHBORS * CLASSES),
        "fusion": fc(2 * HIDDEN, HIDDEN),
        "head": fc(HIDDEN, CLASSES),
        "prior": j.array([1.0, 0.4]),
    }
    if adaptive:
        params["trend"] = j.array([0.25, 0.5])
        params["match"] = fc(HIDDEN, HIDDEN)
    return params


def linear(p, x):
    return x @ p[0] + p[1]


def content(memory, key, strength):
    def unit(x):
        return x * jax.lax.rsqrt(1e-4 + j.square(x).sum(-1, keepdims=True))

    return jax.nn.softmax((unit(memory) @ unit(key)) * (1.0 + jax.nn.softplus(strength)))


def allocate(usage):
    order = j.argsort(usage)
    values = usage[order]
    prefix = j.concatenate((j.ones(1), j.cumprod(values[:-1])))
    return j.zeros_like(usage).at[order].set((1 - values) * prefix)


def step(p, state, token, dnc):
    x = p["embedding"][token]
    i, f, o, g = j.split(linear(p["controller"], j.concatenate((state.hidden, x, state.read))), 4)
    cell = jax.nn.sigmoid(f + 1.0) * state.cell + jax.nn.sigmoid(i) * j.tanh(g)
    h = jax.nn.sigmoid(o) * j.tanh(cell)
    nxt = state._replace(cell=cell, hidden=h)
    if dnc:
        interface = linear(p["interface"], h)
        rk, wk, erase, write = j.split(interface[: 4 * SIZE], 4)
        strengths = interface[4 * SIZE : 4 * SIZE + 2]
        free, allocation, gate = jax.nn.sigmoid(interface[-6:-3])
        bwd, fwd, lookup = jax.nn.softmax(interface[-3:])
        u = state.usage
        usage = (u + (1 - u) * state.write_weight) * (1.0 - free * state.read_weight)
        address = content(state.memory, j.tanh(wk), strengths[0])
        w = gate * (allocation * allocate(usage) + (1 - allocation) * address)
        memory = state.memory * (1.0 - w[:, None] * jax.nn.sigmoid(erase)) + w[:, None] * j.tanh(write)
        links = (1.0 - w[:, None] - w[None, :]) * state.links + w[:, None] * state.precedence[None, :]
        links = links * (1 - j.eye(SLOTS))
        precedence = (1.0 - w.sum()) * state.precedence + w
        read_weight = (
            bwd * (state.read_weight @ links)
            + fwd * (links @ state.read_weight)
            + lookup * content(memory, j.tanh(rk), strengths[1])
        )
        nxt = State(h, cell, read_weight @ memory, memory, usage, w, read_weight, precedence, links)
    return jax.tree.map(lambda a, b: j.where(token != 0, a, b), nxt, state), None


def encode(p, seq, dnc=True):
    state, _ = jax.lax.scan(lambda carry, t: step(p, carry, t, dnc), blank(), seq)
    return j.where(
        (seq != 0).any(), j.tanh(linear(p["output"], j.concatenate((state.hidden, state.read)))), 0.0
    )


def classify(p, sequence, profile, cfg):
    batch, actors, length = sequence.shape
    enc = jax.vmap(lambda seq: encode(p, seq, cfg.dnc))(sequence.reshape(-1, length)).reshape(
        batch, actors, HIDDEN
    )
    own = enc[:, 0]
    if actors > 1:
        neighbors = enc[:, 1:]
        if cfg.adaptive:
            score = (neighbors * linear(p["match"], own)[:, None]).sum(-1) / HIDDEN**0.5
            active = (sequence[:, 1:] != 0).any(-1)
            weights = jax.nn.softmax(j.where(active, score, -1e6), axis=1) * active
            neighbors *= weights[..., None] * active.sum(-1)[:, None, None]
        context = jax.nn.relu(linear(p["social"], neighbors.reshape(batch, -1)))
        context = context * (sequence[:, 1:] != 0).any((1, 2))[:, None]
    else:
        context = j.zeros_like(own)
    fused = jax.nn.relu(linear(p["fusion"], j.concatenate((own, context), 1)))
    logits = linear(p["head"], fused)
    if cfg.adaptive:
        profile, popularity = j.split(profile, 2, -1)
        logits += p["trend"][0] * popularity / (1.0 + jax.nn.softplus(p["trend"][1]) * profile)
    if cfg.profile:
        recent = jax.nn.one_hot(sequence[:, 0].astype(j.int32) - 1, CLASSES)
        weighted = (recent * j.exp(-0.25 * j.arange(length)[::-1])[:, None]).sum(1)
        logits = logits + p["prior"][0] * j.log(0.5 + profile) + p["prior"][1] * j.log1p(4 * weighted)
    return logits, context


def objective(p, batch, cfg):
    sequence, profile, target = batch
    logits, context = classify(p, sequence, profile, cfg)
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, target).mean()
    ae = j.array(0.0)
    if cfg.ae and sequence.shape[1] > 1:
        reconstruction = linear(p["decode"], context).reshape(-1, NEIGHBORS, CLASSES)
        counts = jax.nn.one_hot(sequence[:, 1:].astype(j.int32) - 1, CLASSES).sum(2)
        total = counts.sum(-1, keepdims=True)
        desired = counts / j.maximum(total, 1)
        ae = optax.softmax_cross_entropy(reconstruction, desired).sum() / j.maximum((total > 0).sum(), 1)
    return ce + cfg.ae * ae, {"ce": ce, "ae": ae, "accuracy": (logits.argmax(-1) == target).mean()}
