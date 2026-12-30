"""Recurrent dueling implicit quantile Q learner with distributed epsilon replay."""

from functools import partial

import jax
import jax.numpy as j
import optax

from . import task

HIDDEN = 16
NQ = 8
LENGTH = 10
NSTEP = 2


def init(seed):
    keys = iter(jax.random.split(jax.random.key(seed), 10))

    def layer(*shape):
        return jax.nn.initializers.glorot_uniform()(next(keys), shape)

    # Local convolution over the movement stencil, team recurrence and
    # separate value/advantage heads conditioned on the quantile embedding.
    return {
        "conv": layer(3, 3, 10, 8),
        "direct": layer(10, HIDDEN),
        "memory": layer(HIDDEN * 2, HIDDEN * 4),
        "context": layer(HIDDEN, HIDDEN),
        "tau": layer(16, HIDDEN),
        "advantage": layer(HIDDEN, 1) * 0.1,
        "value": layer(HIDDEN, 1),
    }


def encode(net, x, carry):
    dims = x.shape[:-2]
    grid = x.reshape(-1, 11, 11, 10)
    conv = jax.lax.conv_general_dilated(
        grid, net["conv"], (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )
    features = j.concatenate((conv.reshape(*dims, 121, 8), x[..., :8]), -1)
    z = j.tanh(x @ net["direct"] + 0.3 * features)
    cell, hidden = carry
    pooled = z.mean(axis=(-2, -3))
    gates = j.concatenate((pooled, hidden), -1) @ net["memory"]
    i, f, o, u = j.split(gates, 4, -1)
    cell = jax.nn.sigmoid(f + 1) * cell + jax.nn.sigmoid(i) * j.tanh(u)
    hidden = jax.nn.sigmoid(o) * j.tanh(cell)
    return (cell, hidden), j.tanh(z + (hidden @ net["context"])[..., None, None, :])


def quantiles(net, z, tau):
    emb = j.cos(j.pi * tau[..., None] * j.arange(16)) @ net["tau"]
    weight = jax.nn.relu(emb + 1)
    a = (z * net["advantage"][:, 0]) @ weight[..., None, :, :].swapaxes(-1, -2)
    v = (z.mean(-2) * net["value"][:, 0]) @ weight.swapaxes(-1, -2)
    return v[..., None, :] + a - a.mean(-2, keepdims=True)


def q_mean(net, z):
    # Evaluate 64 midpoint quantiles. Linearity of the head lets us
    # average the cosine embeddings before scoring all legal commands.
    tau = (j.arange(64) + 0.5) / 64
    weight = jax.nn.relu(1 + j.cos(j.pi * tau[:, None] * j.arange(16)) @ net["tau"]).mean(0)
    return (z * weight) @ net["advantage"][:, 0]


def starts(key, n, jitter=True):
    if not jitter:
        return j.full(n, task.CENTER, j.int32)
    offset = jax.random.randint(key, (n, 2), -2, 3)
    return task.CENTER + offset @ j.array([40, 1])


def rollout(tab, net, key, epsilon, n=2, method="iqn", jitter=True, trace=False, age_cost=0.0, start=None):
    init_key, rng = jax.random.split(key)
    if start is None:
        start = starts(init_key, n, jitter)
    age = j.ones(len(tab.nodes))
    memory = (j.zeros(HIDDEN), j.zeros(HIDDEN))
    direction = j.stack((j.cos(2 * j.pi * j.arange(n) / n), j.sin(2 * j.pi * j.arange(n) / n)), -1)

    def tick(carry, key):
        pos, age, memory = carry
        feat, valid = task.features(tab, pos, age)
        # Position and candidate travel projected onto an identity-dependent
        # axis distinguish co-located vehicles at the symmetric reset.
        side = (direction[:, None] * (tab.xy[tab.end[pos]] - 8)).sum(-1) / 8
        x = j.concatenate((feat, side[..., None], valid[..., None]), -1)
        memory_next, z = encode(net, x, memory)
        score = q_mean(net, z)
        if method == "greedy":
            score = feat[..., 0]
        if method == "random":
            score = j.zeros_like(score)
        a, b = jax.random.split(key)
        noise = jax.random.uniform(a, score.shape)
        sample = jax.random.uniform(b, (n, 1)) < epsilon
        command = j.argmax(j.where(valid, j.where(sample, noise, score), -j.inf), -1)
        nxt, (reward, spent, hits, collision) = task.step(tab, pos, age, command)
        info = (nxt[1].mean(), spent.mean(), hits.any(0).mean(), collision.sum())
        if trace:
            row = (nxt, hits, spent)
        else:
            if age_cost:
                # A dense holding cost complements the difference reward.
                # Centering at 15 is a constant over the fixed horizon.
                reward -= age_cost * (nxt[1].mean() - 15)
            row = (x.astype(j.float16), command, reward, memory)
        return (*nxt, memory_next), (info, row)

    _, (info, rows) = jax.lax.scan(tick, (start, age, memory), jax.random.split(rng, task.H))
    aoi, used, collected, collisions = info
    stats = j.stack(((1 + aoi.sum()) / (task.H + 1), used.sum(), collected.mean(), collisions.sum()))
    return stats, rows


def two_step(reward, terminal, boot, gamma=0.99):
    live = ~terminal[:, :LENGTH]
    r = reward[:, :LENGTH] + gamma * live * reward[:, 1 : LENGTH + 1]
    keep = live & ~terminal[:, 1 : LENGTH + 1]
    return r[..., None, None] + gamma**2 * keep[..., None, None] * boot


def loss_fn(net, target, samples, key, weights, legacy=False):
    x, act, reward, init_mem, terminal = samples
    x = x.astype(j.float32)
    carry = jax.tree.map(lambda v: v[:, 0], init_mem)

    def solve(p):
        _, z = jax.lax.scan(lambda c, inp: encode(p, inp, c), carry, x.swapaxes(0, 1))
        return z.swapaxes(0, 1)

    z = solve(net)
    zt = solve(target)
    k1, k2 = jax.random.split(key)
    shape = (len(x), LENGTH, NQ)

    def draw(key):
        raw = jax.random.uniform(key, shape)
        return raw if legacy else (raw + j.arange(NQ)) / NQ

    quant = draw(k1)
    pred = quantiles(net, z[:, :LENGTH], quant)
    output = j.take_along_axis(pred, act[:, :LENGTH, ..., None, None], -2).squeeze(-2)
    best = j.argmax(j.where(x[:, NSTEP:, ..., -1] > 0, q_mean(net, z[:, NSTEP:]), -j.inf), -1)
    targets = quantiles(target, zt[:, NSTEP:], draw(k2))
    boot = j.take_along_axis(targets, best[..., None, None], -2).squeeze(-2)
    returns = jax.lax.stop_gradient(two_step(reward, terminal, boot))
    delta = returns[..., None, :] - output[..., None]
    w = j.abs(quant[:, :, None, :, None] - (delta < 0))
    objective = (w * optax.huber_loss(delta)).mean((1, 2, 3, 4))
    return (objective * weights).mean(), j.abs(delta).mean((1, 2, 3, 4))


def learner(tab, seed, n=2, actors=32, minibatch=32, repeats=32, size=4096, age_cost=0.0, legacy=False):
    net = init(seed)
    opt = optax.chain(optax.clip_by_global_norm(10), optax.adam(5e-4, eps=1e-5))
    eps = j.maximum(0.001, 0.4 ** (1 + 7 * j.linspace(0, 1, actors)))
    seq = LENGTH + NSTEP
    chunk = 20
    incoming = actors * chunk
    if incoming > size:
        raise ValueError("Increase replay buffer or reduce actors")
    spec = jax.eval_shape(lambda: rollout(tab, net, jax.random.key(0), 0.0, n))[1]
    empty = (
        *jax.tree.map(lambda v: j.zeros((size, seq, *v.shape[1:]), v.dtype), spec),
        j.zeros((size, seq), bool),
    )
    initial = (net, jax.tree.map(j.copy, net), opt.init(net), empty, j.zeros(size), j.array(0))

    @partial(jax.jit, donate_argnums=(0,))
    def train(state, key):
        net, target, os, replay, priority, pointer = state
        ks, kr, ku = jax.random.split(key, 3)
        stats, data = jax.vmap(lambda k, e: rollout(tab, net, k, e, n, age_cost=age_cost))(
            jax.random.split(ks, actors), eps
        )
        data = (*data, j.broadcast_to(j.arange(task.H) == task.H - 1, (actors, task.H)))
        # Draw a different time offset in each of the 20 strata per actor.
        support = task.H - (seq if legacy else LENGTH) + 1
        starts = (jax.random.uniform(kr, (actors, chunk)) + j.arange(chunk)) * support / chunk
        # Only the bootstrap suffix can reach beyond the terminal transition.
        times = j.minimum(starts.astype(j.int32)[..., None] + j.arange(seq), task.H - 1)
        index = (pointer + j.arange(incoming)) % size

        def insert(buf, v):
            rows = v[j.arange(actors)[:, None, None], times].reshape(incoming, seq, *v.shape[2:])
            return buf.at[index].set(rows)

        replay = jax.tree.map(insert, replay, data)
        priority = priority.at[index].set(j.maximum(1.0, priority.max()))

        def mini(params, key):
            net, target, os, p = params
            kr, kt = jax.random.split(key)
            mass = p**0.6
            ids = jax.random.choice(kr, size, (minibatch,), p=mass / mass.sum())
            batch = jax.tree.map(lambda b: b[ids], replay)
            weights = j.maximum(0.001, mass[ids]) ** (-0.4)
            (value, err), grad = jax.value_and_grad(loss_fn, has_aux=True)(
                net, target, batch, kt, weights / weights.max(), legacy
            )
            change, os = opt.update(grad, os)
            net = optax.apply_updates(net, change)
            target = optax.incremental_update(net, target, 0.01)
            p = p.at[ids].set(0.01 + err)
            return (net, target, os, p), value

        (net, target, os, priority), losses = jax.lax.scan(
            mini, (net, target, os, priority), jax.random.split(ku, repeats)
        )
        return (net, target, os, replay, priority, pointer + incoming), (stats.mean(0), losses.mean())

    return initial, train
