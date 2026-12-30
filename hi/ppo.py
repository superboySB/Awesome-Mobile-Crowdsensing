"""Hybrid Beta/categorical PPO with identity rewards and differentiable social angles."""

import jax
import jax.numpy as j
import optax

from mcs.learn import gae

from . import world as w


def init(seed):
    keys = iter(jax.random.split(jax.random.key(seed), 10))

    def W(i, o):
        return jax.nn.initializers.glorot_uniform()(next(keys), (i, o))

    return {
        "embed": W(23, 48),
        "hidden": W(48, 32),
        "air": W(32, 4) * 0.1,
        "ground": W(38, 16),
        "score": W(16, 1) * 0.05,
        "values": W(32, 4) * 0.1,
        "guess": W(19, 24),
        "identity": W(24, 4),
    }


def model(p, x, roads, prior):
    labels = j.broadcast_to(j.eye(4), x.shape[:-1] + (4,))
    h = j.tanh(j.concatenate((x, labels), axis=-1) @ p["embed"])
    h = j.tanh(h @ p["hidden"])
    raw = h[..., :2, :] @ p["air"]
    beta = jax.nn.softplus(2.0 + raw) + 1.02
    car = j.broadcast_to(h[..., 2:, None, :], roads.shape[:-1] + (32,))
    z = j.tanh(j.concatenate((car, roads), -1) @ p["ground"])
    logits = prior + (z @ p["score"])[..., 0]
    identity = j.tanh(x @ p["guess"]) @ p["identity"]
    return beta, logits, h @ p["values"], identity, z


def logp(beta, logits, y, a):
    alpha, b = j.split(beta, 2, -1)
    logj = j.log(y) * (alpha - 1) + j.log1p(-y) * (b - 1) - jax.scipy.special.betaln(alpha, b)
    cat = j.take_along_axis(jax.nn.log_softmax(logits), a[..., None], axis=-1)[..., 0]
    return j.concatenate((logj.sum(-1), cat), -1)


def utility(s, t, failures):
    """Realized service with idle energy reserved for unfinished slots."""
    idle = w.consumption(0.0) / w.BUDGET
    projected = s._replace(cost=s.cost + (w.STEPS - t) * idle)
    return w.measures(projected, failures, 0.0)[4]


def beta_draw(key, shape):
    """Parallel Marsaglia–Tsang proposals, using both shape parameters > 1.

    A rejection loop inside 100 recurrent slots synchronizes the host on
    every iteration. Evaluate 12 proposals together and take the first
    accepted one. Fail visibly on exhaustion rather than returning the mean.
    """
    kn, ku = jax.random.split(key)
    d = shape[..., None] - 1 / 3
    z = jax.random.normal(kn, shape.shape + (12,))
    u = jax.random.uniform(ku, z.shape)
    v = (1 + z / j.sqrt(9 * d)) ** 3
    test = (v > 0) & (j.log(u) < 0.5 * z * z + d * (1 - v + j.log(j.maximum(v, 1e-20))))
    gamma = j.take_along_axis(d * v, j.argmax(test, -1)[..., None], -1)[..., 0]
    gamma = j.where(test.any(-1), gamma, j.nan)
    a, b = j.split(gamma, 2, -1)
    return a / (a + b)


def execute(
    m, p, key, method, shifted=True, eoi=True, trace=False, team_gain=0.0, events=False, relay_mode="legacy"
):
    initkey, actkey = jax.random.split(key)
    state = w.reset(m, initkey, shifted)

    def tick(carry, item):
        s, failures, prior_eff = carry
        t, key = item
        x, roads, prior, aim = w.features(m, s, t)
        beta, logits, values, identity, _ = model(p, x, roads, prior)
        a, b = j.split(beta, 2, -1)
        k1, k2 = jax.random.split(key)
        if method == "train":
            sample = beta_draw(k1, beta) if team_gain else jax.random.beta(k1, a, b)
            y = j.clip(sample, 1e-5, 1 - 1e-5)
            choice = jax.random.categorical(k2, logits)
        else:
            y = a / (a + b)
            choice = logits.argmax(-1)
        if method == "greedy":
            y = j.column_stack((j.full(2, 0.5), j.minimum(j.linalg.norm(aim[:2], axis=1) / 200, 1.0)))
            choice = prior.argmax(-1)
        if method == "random":
            y = jax.random.uniform(k1, (2, 2))
            choice = jax.random.categorical(k2, j.where(prior < -1e5, -1e6, 0.0))
        heading = j.arctan2(aim[:2, 1], aim[:2, 0]) + 2 * j.pi * (y[:, 0] - 0.5)
        delta = 200 * y[:, 1, None] * j.stack((j.cos(heading), j.sin(heading)), 1)
        nxt, reward, bad, relay = w.step(m, s, t, delta, choice, events, relay_mode)
        failures += bad.sum()
        if team_gain:
            # Potential differences telescope to the terminal metric before
            # discounting. Only the training critic and advantages receive it.
            current = utility(nxt, t + 1, failures)
            reward += team_gain * (current - prior_eff)
            prior_eff = current
        row = None
        if method == "train":
            intrinsic = j.diag(jax.nn.softmax(identity))
            own = reward + (0.003 * intrinsic if eoi else 0.0)
            other = j.stack((reward[1], reward[0], reward[:2].mean(), reward[:2].mean()))
            ground = j.stack((reward[2:].mean(), reward[2:].mean(), reward[3], reward[2]))
            r = 100 * j.stack((own, other, ground, j.full(4, reward.mean())), 1)
            row = (x, roads, prior, y, choice, logp(beta, logits, y, choice), values, r)
        if trace:
            row = (nxt.pos, relay, nxt.load, nxt.last, nxt.node)
        return (nxt, failures, prior_eff), (bad.sum(), nxt.last[:2].sum(), row)

    (state, _, _), (bad, air, rows) = jax.lax.scan(
        tick, (state, j.array(0.0), j.array(0.0)), (j.arange(w.STEPS), jax.random.split(actkey, w.STEPS))
    )
    return w.measures(state, bad.sum(), air.sum()), rows


def mix(angles, adv):
    phi, theta = (j.pi * 0.5 * jax.nn.sigmoid(angles)).T
    return j.cos(phi) * adv[..., 0] + j.sin(phi) * (
        j.sqrt(2.0) * j.cos(theta) * adv[..., 1] + j.sin(theta) * adv[..., 2]
    )


def objective(p, batch, eoi):
    x, roads, prior, y, a, old, target, adv = batch
    beta, logits, v, identity, _ = model(p, x, roads, prior)
    ratio = j.exp(j.clip(logp(beta, logits, y, a) - old, -10, 10))
    actor = -j.minimum(ratio * adv, j.clip(ratio, 0.8, 1.2) * adv).mean()
    guess = -(jax.nn.log_softmax(identity) * j.eye(4)).sum(-1).mean()
    return actor + 0.25 * optax.huber_loss(v, target).mean() + (0.05 * guess if eoi else 0)


def meta_step(p, data, adv, angles):
    # Project the one-step inner update onto the independent output parameters.
    # Its dot product with the global policy gradient estimates the change in team return.
    x, roads, prior, y, a = data[:5]
    beta, logits, _, _, z = model(p, x, roads, prior)
    air = jax.grad(lambda params: logp(params, logits, y, a).sum())(beta)
    grad_car = jax.nn.one_hot(a, logits.shape[-1]) - jax.nn.softmax(logits)
    car = j.sum(grad_car[..., None] * z, axis=-2)
    g = j.concatenate((j.pad(air, ((0, 0), (0, 0), (0, 12))), car), 1)
    # per-agent policy gradients for each advantage component
    vectors = j.einsum("bik,biw->ikw", adv, g) / len(g)
    global_g = vectors[:, 3]
    scale = j.linalg.norm(global_g, axis=-1) * j.linalg.norm(vectors[:, :3], axis=(-1, -2))

    def alignment(param):
        mixed = mix(param, vectors.transpose(2, 0, 1)).T
        return ((mixed * global_g).sum(-1) / (scale + 1e-7)).sum()

    return j.clip(angles + 0.08 * jax.grad(alignment)(angles), -4, 4)


def build(m, seed, worlds, updates, eoi, hcopo, team_gain=0.0, relay_mode="legacy"):
    p = init(seed)
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(optax.cosine_decay_schedule(0.0025, updates * 12, 0.15), eps=1e-5),
    )

    @jax.jit
    def update(state, key):
        p, os, angles = state
        k1, k2 = jax.random.split(key)
        _, data = jax.vmap(
            lambda k: execute(m, p, k, "train", eoi=eoi, team_gain=team_gain, relay_mode=relay_mode),
            out_axes=1,
        )(jax.random.split(k1, worlds))
        *samples, v, r = data
        adv = gae(r, v, 0.97, 0.93)
        target = adv + v
        adv = (adv - adv.mean((0, 1), keepdims=True)) / (adv.std((0, 1), keepdims=True) + 1e-5)

        def flat(x):
            return x.reshape(-1, *x.shape[2:])

        samples = jax.tree.map(flat, tuple(samples))
        adv = flat(adv)
        if hcopo:
            angles = meta_step(p, samples, adv, angles)
        weight = mix(angles, adv) if hcopo else adv[..., 0]
        train_data = (*samples, flat(target), weight)
        order = jax.vmap(lambda key: jax.random.permutation(key, len(weight)))(
            jax.random.split(k2, 3)
        ).reshape(12, -1)

        def minibatch(state, idx):
            p, os = state
            data = jax.tree.map(lambda a: a[idx], train_data)
            loss, grad = jax.value_and_grad(objective)(p, data, eoi)
            step, os = opt.update(grad, os, p)
            return (optax.apply_updates(p, step), os), loss

        (p, os), loss = jax.lax.scan(minibatch, (p, os), order)
        return (p, os, angles), loss.mean()

    return (p, opt.init(p), j.zeros((4, 2))), update
