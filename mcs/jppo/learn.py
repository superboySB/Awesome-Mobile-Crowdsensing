"""On-policy joint PPO with recurrent mini-batches that never cross episodes."""
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as j
import optax

from mcs.learn import gae, optimizer

from .policy import (
    MEMORY,
    likelihood,
    make_actor,
    movement,
    observe,
    predict,
    raster,
    rule,
)
from .world import HORIZON, decode, metrics, reset, step


@dataclass(frozen=True)
class Train:
    seed: int = 1
    rounds: int = 2500
    worlds: int = 8
    recurrent: bool = True
    sequence: int = 5
    epochs: int = 4
    minibatches: int = 4
    lr: float = .00025
    imitation: float = 2.
    every: int = 10
    reserve: int = 0  # 0 fixed, 1 route-dependent, 2 route-dependent with direct approaches

    def __post_init__(self):
        if min(self.rounds, self.worlds, self.sequence, self.epochs, self.minibatches, self.lr, self.every) <= 0:
            raise ValueError("Positive training parameters required")
        if HORIZON % self.sequence or self.worlds * HORIZON % (self.sequence * self.minibatches):
            raise ValueError("Minibatches must contain complete sequences")
        if self.reserve not in (0, 1, 2):
            raise ValueError("Unknown route setting")
        if self.imitation < 0:
            raise ValueError("Nonnegative imitation weight required")


class Sample(NamedTuple):
    vector: j.ndarray
    image: j.ndarray
    category: j.ndarray
    command: j.ndarray
    logp: j.ndarray
    value: j.ndarray
    reward: j.ndarray


def rollout(net, points, key, recurrent=True, method="jppo", train=False, tape=False, reserve=False, explain=False):
    batch = len(points)
    keys = jax.random.split(key, HORIZON)

    def tick(carry, k):
        state, memory = carry
        ka, km = jax.random.split(k)
        nxt = memory
        if method == "random":
            mode = decode(jax.random.randint(ka, (batch,), 0, 4))
            delta = jax.random.uniform(km, (batch, 2, 2), minval=-1., maxval=1.)
        else:
            vector, axes = jax.vmap(lambda s, p: observe(s, p, reserve))(state, points)
            if method == "jppo":
                image = jax.vmap(raster)(state, points)
                nxt, y, *weights = predict(net, memory, vector, image, recurrent, explain)
                if train:
                    category = jax.random.categorical(ka, y.logits)
                    command = y.mean + y.std * jax.random.normal(km, y.mean.shape)
                else:
                    category, command = j.argmax(y.logits, -1), y.mean
            elif method == "rule":
                category, command = rule(vector)
            elif method == "collect":
                category = j.zeros(batch, j.int32)
                forward = 1 - 2 * vector[..., 2]
                command = j.stack((forward, j.zeros_like(forward)), -1)
            else:
                raise ValueError(method)
            mode, delta = jax.vmap(movement)(state, axes, category, command)
        new, reward = jax.vmap(step)(state, points, mode, delta)
        data = new if tape else None
        if explain:
            data = new, weights[0], category
        if train:
            # Clamp station rewards, which diverge as travel tends to zero.
            acquired = ((state.remaining - new.remaining) * points[..., 2]).sum(-1) / 5.
            if reserve:
                # Bounded replenishment reward, paid only for actual stock.
                # This removes the zero-displacement singularity during PPO.
                distance = (new.distance - state.distance).sum(-1)
                refill = (new.charged - state.charged).sum(-1)
                reward = acquired + .025 * refill - .1 * distance - (new.energy < 2.).mean(-1)
            else:
                reward = j.clip(reward / 10., -1., 1.) + acquired
            logp, _ = likelihood(y, category, command)
            data = memory, Sample(vector, image, category, command, logp, y.value, reward)
        return (new, nxt), data

    initial = jax.tree.map(lambda z: j.broadcast_to(z, (batch, *z.shape)), reset())
    carry = (initial, j.zeros((batch, *MEMORY)))
    (end, _), data = jax.lax.scan(tick, carry, keys)
    return jax.vmap(metrics)(end, points), data


def sequences(x, length):
    """[T,B,...] to [L,(T/L)*B,...]."""
    _, worlds, *dims = x.shape
    windows = x.reshape((-1, length, worlds, *dims)).swapaxes(0, 1)
    return windows.reshape((length, -1, *dims))


def loss(net, start, sample, advantage, returns, cfg):
    def tick(memory, x):
        return predict(net, memory, x[0], x[1], cfg.recurrent)

    _, y = jax.lax.scan(tick, start, (sample.vector, sample.image))
    logp, entropy = likelihood(y, sample.category, sample.command)
    ratio = j.exp(logp - sample.logp)
    surrogate = -j.minimum(advantage * ratio, advantage * j.clip(ratio, .9, 1.1)).mean()
    clipped = sample.value + j.clip(y.value - sample.value, -.1, .1)
    critic = .5 * j.maximum((y.value - returns) ** 2, (clipped - returns) ** 2).mean()
    target, move = rule(sample.vector)
    action_cost = optax.softmax_cross_entropy_with_integer_labels(y.logits, target).mean()
    imitation = action_cost + ((y.mean - move) ** 2).mean()
    total = surrogate + .1 * critic - .01 * entropy.mean() + cfg.imitation * imitation
    return total, j.array([surrogate, critic, imitation, entropy.mean()])


def build(cfg):
    steps = cfg.epochs * cfg.minibatches
    opt = optimizer(cfg.lr, steps * cfg.rounds)
    net = make_actor(cfg.seed)
    count = HORIZON * cfg.worlds // cfg.sequence

    @jax.jit
    def update(state, points, key):
        ka, kb = jax.random.split(key)
        _, (memory, trace) = rollout(state[0], points, ka, cfg.recurrent, train=True, reserve=cfg.reserve)
        advantage = gae(trace.reward, trace.value, gamma=.99, lam=.95)
        returns = advantage + trace.value
        norm = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
        x = jax.tree.map(lambda a: sequences(a, cfg.sequence), (trace, norm, returns))
        initial = memory[::cfg.sequence].reshape((count, *MEMORY))
        orders = jax.vmap(lambda k: jax.random.permutation(k, count))(jax.random.split(kb, cfg.epochs))

        def learn(carry, indices):
            params, internal = carry
            batch = jax.tree.map(lambda a: a[:, indices], x)
            (_, losses), grad = jax.value_and_grad(loss, has_aux=True)(params, initial[indices], *batch, cfg)
            updates, internal = opt.update(grad, internal, params)
            return (optax.apply_updates(params, updates), internal), losses

        result, losses = jax.lax.scan(learn, state, orders.reshape((steps, -1)))
        return result, losses.mean(0)

    return (net, opt.init(net)), update
