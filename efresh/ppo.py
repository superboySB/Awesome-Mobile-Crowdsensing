"""Recurrent residual Gaussian policy. Sequence minibatches preserve action history."""

import jax
import jax.numpy as j
import optax

from mcs.learn import gae

from . import mission as m

STD = j.array([0.22, 0.22, 0.40])
WIDTH = 24


def init(seed):
    keys = iter(jax.random.split(jax.random.key(seed), 4))

    def weight(a, b):
        return jax.nn.initializers.glorot_uniform()(next(keys), (a, b))

    return (
        weight(14 + WIDTH, 4 * WIDTH),
        weight(14 + WIDTH, WIDTH),
        weight(WIDTH, 3) * 0.03,
        weight(WIDTH, 1) * 0.05,
    )


def policy(p, carry, features):
    c, h = carry
    i, f, o, g = j.split(j.concatenate((features, h), -1) @ p[0], 4, -1)
    c = jax.nn.sigmoid(f + 1) * c + jax.nn.sigmoid(i) * j.tanh(g)
    h = jax.nn.sigmoid(o) * j.tanh(c)
    z = j.tanh(j.concatenate((h, features), -1) @ p[1])
    return (c, h), (z @ p[2], (z @ p[3])[..., 0])


def flight(
    p,
    seed,
    n,
    method="learned",
    jitter=True,
    trace=False,
    guard=False,
    reserve=False,
    trim=False,
    saturate=False,
):
    a, b = jax.random.split(seed)
    s = m.reset(a, n, jitter)
    h = (j.zeros((n, WIDTH)), j.zeros((n, WIDTH)))
    noise = jax.random.normal(b, (m.H, n, 3))

    def tick(carry, noise):
        s, h = carry
        target, duration, x = m.guide(s, guard)
        next_h, (mu, v) = policy(p, h, x)
        z = mu + (STD * noise if method == "train" else 0.0)
        delta = (target - s.pos) / 62.5
        # A learned correction handles partially emptied groups of sensors.
        move = delta + (0.20 if saturate else 0.45) * j.tanh(z[:, :2])
        ratio = duration / 60 * j.clip(1.0 + 0.45 * j.tanh(z[:, 2]), 0, 1.5)
        if guard:
            corrected = s.pos + 62.5 * move
            unsafe = m.crosses(s.pos, corrected, m.WALLS) | ((corrected < 0) | (corrected >= 993.75)).any(
                -1
            )
            move = j.where(unsafe[:, None], delta, move)
        command = j.column_stack((move, ratio))
        if method == "random":
            command = j.column_stack((noise[:, :2], 0.5 + 0.5 * j.tanh(noise[:, 2])))
        if method == "greedy":
            command = j.column_stack((delta, duration / 60))
        if reserve and method != "random":
            # Validate the actual endpoint, including the distance limit.
            # The first-hop waypoint can also be unsafe in a blocked pocket.
            shift = command[:, :2] * 62.5
            shift *= j.minimum(1.0, 999.9 / m.distance(shift))[:, None]
            endpoint = s.pos + shift
            invalid = m.crosses(s.pos, endpoint, m.WALLS) | ((endpoint < 0) | (endpoint >= 993.75)).any(-1)
            shift = j.where(invalid[:, None], 0.0, shift)
            if trim:
                clipped = m.trim_leg(s, shift)
                if saturate and method != "greedy":
                    # Let the third action choose how far inside the disk
                    # to stop, rather than how much demand to leave behind.
                    fraction = jax.nn.sigmoid(3 * z[:, 2:3] - 2)
                    shift = clipped + (shift - clipped) * fraction
                else:
                    shift = clipped
            fraction = j.clip(1.0 + 0.25 * j.tanh(z[:, 2]), 0, 1)
            if saturate:
                fraction = j.ones_like(fraction)
            command = j.column_stack((shift / 62.5, fraction))
        if method != "random":
            command = j.where((s.bits > 0.001).any(), command, 0.0)
        nxt, reward, (sent, latency, cost, hits, *details) = m.step(
            s, command, method == "greedy", reserve and method != "random", detailed=trace
        )
        if trace:
            row = (nxt.pos, sent.sum(-1), cost, hits, sent, details[0], reward)
        elif method == "train":
            if saturate:
                credit = sent.sum(-1) * 0.20 - cost * 0.009
            elif trim:
                # Emphasize delivered data per joule over counting successful
                # slots. Preserve the unshaped environment metric in reports.
                credit = reward * 0.02 + sent.sum(-1) * 0.15 - cost * 0.01
            else:
                credit = reward * 0.2 + sent.sum(-1) * 0.05 - cost * 0.001
            row = (x, z, mu, v, credit, h)
        else:
            row = None
        return (nxt, next_h), (j.array([reward, latency.max(), hits.sum(), sent.sum()]), row)

    (end, _), (metrics, rows) = jax.lax.scan(tick, (s, h), noise)
    stats = j.concatenate(
        (
            m.quality(end),
            j.stack(
                (
                    metrics[:, 0].sum(),
                    metrics[:, 1].mean(),
                    metrics[:, 2].sum(),
                    (metrics[:, 3] > 0).sum(),
                )
            ),
        )
    )
    return stats, rows


def loss(net, data):
    obs, action, prior, adv, ret, init_h = data
    _, (mu, v) = jax.lax.scan(lambda h, x: policy(net, h, x), init_h, obs)
    logratio = (((action - prior) / STD) ** 2 - ((action - mu) / STD) ** 2).sum(-1) * 0.5
    ratio = j.exp(j.clip(logratio, -12, 12))
    surrogate = j.minimum(adv * ratio, adv * j.clip(ratio, 0.9, 1.1))
    return -surrogate.mean() + 0.1 * optax.huber_loss(v, ret).mean()


def build(seed, n, worlds, updates, guard=False, reserve=False, trim=False, saturate=False):
    p = init(seed)
    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(optax.cosine_decay_schedule(0.0015, updates * 12, 0.15), eps=1e-5),
    )

    @jax.jit
    def update(state, key):
        k1, k2 = jax.random.split(key)
        stats, data = jax.vmap(
            lambda k: flight(
                state[0], k, n, "train", guard=guard, reserve=reserve, trim=trim, saturate=saturate
            ),
            out_axes=1,
        )(jax.random.split(k1, worlds))
        x, z, mu, v, reward, h = data
        adv = gae(reward, v, 0.99, 0.95)
        ret = adv + v
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        width = 20
        count = worlds * m.H // width

        def blocks(a):
            return a.reshape(-1, width, *a.shape[1:]).swapaxes(1, 2).reshape(count, width, *a.shape[2:])

        sequences = jax.tree.map(blocks, (x, z, mu, adv, ret, h))
        order = jax.vmap(lambda k: jax.random.permutation(k, count))(jax.random.split(k2, 3)).reshape(
            12, -1
        )

        def minibatch(state, index):
            net, os = state
            *items, memory = jax.tree.map(lambda a: a[index].swapaxes(0, 1), sequences)
            samples = (*items, jax.tree.map(lambda a: a[0], memory))
            value, g = jax.value_and_grad(loss)(net, samples)
            delta, os = opt.update(g, os)
            return (optax.apply_updates(net, delta), os), value

        state, losses = jax.lax.scan(minibatch, state, order)
        return state, stats.mean(1), losses.mean()

    return (p, opt.init(p)), update
