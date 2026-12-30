"""Independent Q-critic PPO, vectorized over vehicles, tasks and game replicas."""

from dataclasses import dataclass

import jax
import jax.numpy as j
import optax

from mcs.learn import gae, sample_logp


@dataclass(frozen=True)
class Training:
    seed: int = 1
    updates: int = 1000
    batch: int = 16
    epochs: int = 4
    minibatches: int = 4
    every: int = 50
    validation: int = 128
    lr: float = 0.0003
    cooperation: float = 0.0
    quality_bonus: float = 0.0
    pacing: int = 0

    def __post_init__(self):
        if self.pacing not in (0, 1):
            raise ValueError("Use --pacing 0 or 1")
        if min(self.updates, self.batch, self.epochs, self.minibatches, self.every, self.validation) < 1:
            raise ValueError("Training counts must be positive")
        if not 0 <= self.cooperation <= 1 or not self.lr > 0 or not self.quality_bonus >= 0:
            raise ValueError("Check learning rate and cooperation")


def initialize(seed, users, pacing=0):
    """One 128-128 network per vehicle with independent policy and Q heads."""

    def individual(key):
        def layer(k, shape, scale=1.0):
            return jax.nn.initializers.orthogonal(scale)(k, shape), j.zeros(shape[1])

        a, b, pi, q = jax.random.split(key, 4)
        return (
            layer(a, (users + 3 + 3 * pacing, 128)),
            layer(b, (128, 128)),
            layer(pi, (128, 6), 0.01),
            layer(q, (128, 6)),
        )

    return jax.vmap(individual)(jax.random.split(jax.random.key(seed), users))


def predict(params, x):
    def linear(y, layer):
        weights, bias = layer
        return j.einsum("...ui,uij->...uj", y, weights) + bias

    for layer in params[:2]:
        x = jax.nn.relu(linear(x, layer))
    return linear(x, params[2]), linear(x, params[3])


def rollout(game, params, key, method="sample"):
    """Collect an entire game. All methods consume the same task stream."""

    def round_step(s, inputs):
        task, noise, t = inputs
        obs = game.observe(s, task)
        if method in ("sample", "mode", "train"):
            if params[0][0].shape[1] > game.c.users + 3:
                # Quality is uniquely identified by the posted budget.
                fraction = (game.c.rounds - t) / game.c.rounds
                margin = s.energy / 50.0 - fraction
                quality = (obs[:, -1] - 1.6) * 10.0
                obs = j.column_stack((obs, quality, margin, j.full_like(margin, fraction)))
            logits, q = predict(params, obs)
            action = j.argmax(logits if method == "mode" else logits + noise, -1)
        elif method == "random":
            action = j.argmax(noise, -1)
        elif method == "reply":
            action = game.best_reply(s, task)
        elif method == "minimum":
            action = j.ones(game.c.users, j.int32)
        else:
            raise ValueError(method)
        nxt, reward, stats = game.step(s, task, action)
        if method == "train":
            old_logp = sample_logp(jax.nn.log_softmax(logits), action)
            value = (jax.nn.softmax(logits) * q).sum(-1)
            quality = (game.quality[task] - 30.0) * nxt.previous
            return nxt, (obs, action, old_logp, value, sample_logp(q, action), reward, quality)
        return nxt, (task, nxt, reward, stats)

    return jax.lax.scan(round_step, game.reset(), (*game.draw(key), j.arange(game.c.rounds)))[1]


def metrics(tape):
    _, states, rewards, stats = tape
    return dict(vehicle=rewards.mean(), remaining=states.energy[-1].mean(), **jax.tree.map(j.mean, stats))


def evaluate(game, method):
    def run(params, key):
        return metrics(rollout(game, params, key, method))

    return jax.jit(jax.vmap(run, (None, 0)))


def loss(params, obs, action, old_logp, old_q, adv, target):
    logits, q = predict(params, obs)
    logp = jax.nn.log_softmax(logits)
    ratio = j.exp(sample_logp(logp, action) - old_logp)
    policy = -j.minimum(adv * ratio, adv * j.clip(ratio, 0.9, 1.1))
    current = sample_logp(q, action)
    clipped = old_q + j.clip(current - old_q, -0.1, 0.1)
    value = 0.5 * j.maximum((current - target) ** 2, (clipped - target) ** 2)
    entropy = -(j.exp(logp) * logp).sum(-1)
    # Sum individual mean objectives. No vehicle shares any parameters.
    total = (policy + 0.1 * value - 0.01 * entropy).mean(0).sum()
    return total, {"value_loss": value.mean(), "policy_loss": policy.mean(), "entropy": entropy.mean()}


def build(game, cfg):
    count = cfg.batch * game.c.rounds
    if count % cfg.minibatches:
        raise ValueError("batch * rounds must be divisible by minibatches")
    opt = optax.adam(cfg.lr)
    params = initialize(cfg.seed, game.c.users, cfg.pacing)
    initial = (params, opt.init(params))

    @jax.jit
    def update(state, key):
        sample, order = jax.random.split(key)
        data = jax.vmap(lambda k: rollout(game, state[0], k, "train"), out_axes=1)(
            jax.random.split(sample, cfg.batch)
        )
        obs, action, old_logp, value, old_q, reward, quality = data
        signal = reward + cfg.cooperation * (reward.mean(-1, keepdims=True) - reward)
        if cfg.quality_bonus:
            signal = signal + cfg.quality_bonus * quality
        adv = gae(signal, value, gamma=0.99, lam=0.95)
        target = value + adv
        adv = (adv - adv.mean((0, 1))) / (adv.std((0, 1)) + 1e-8)
        batch = jax.tree.map(
            lambda x: x.reshape((count, *x.shape[2:])), (obs, action, old_logp, old_q, adv, target)
        )
        ids = jax.vmap(lambda k: jax.random.permutation(k, count))(
            jax.random.split(order, cfg.epochs)
        ).reshape(cfg.epochs * cfg.minibatches, -1)

        def minibatch(state, rows):
            params, optimizer = state
            (_, stats), grad = jax.value_and_grad(loss, has_aux=True)(params, *(x[rows] for x in batch))
            step, optimizer = opt.update(grad, optimizer)
            return (optax.apply_updates(params, step), optimizer), stats

        new_state, logs = jax.lax.scan(minibatch, state, ids)
        return new_state, dict(train_vehicle=reward.mean(), **jax.tree.map(j.mean, logs))

    return initial, update
