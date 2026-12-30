"""Synchronous clipped PPO with a learned position-embedding prediction bonus."""
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as j
import optax

from mcs.learn import gae, optimizer

from .policy import (
    Observation,
    curiosity,
    make_actor,
    make_emd,
    observe,
    predict,
    raster,
    rule,
)
from .world import HORIZON, encode, metrics, reset, step


@dataclass(frozen=True)
class Train:
    seed: int = 1
    rounds: int = 2500
    worlds: int = 8
    eta: float = .3
    epochs: int = 4
    minibatches: int = 4
    lr: float = .0003
    imitation: float = .25
    every: int = 25
    stock: float = 40.
    stabilized: bool = False

    def __post_init__(self):
        if min(self.rounds, self.worlds, self.epochs, self.minibatches, self.lr, self.every) <= 0:
            raise ValueError("Positive training parameters required")
        if self.worlds * HORIZON % self.minibatches:
            raise ValueError("Minibatches must divide the rollout")
        if min(self.imitation, self.eta, self.stock) < 0:
            raise ValueError("Nonnegative imitation, curiosity and station capacity required")


class Sample(NamedTuple):
    obs: Observation
    category: j.ndarray
    heading: j.ndarray
    logp: j.ndarray
    value: j.ndarray
    reward: j.ndarray
    start: j.ndarray
    end: j.ndarray


def likelihood(mode, navigation, category, heading):
    logm = jax.nn.log_softmax(mode)
    logn = jax.nn.log_softmax(navigation)
    action = j.take_along_axis(logm, category[..., None], -1)[..., 0]
    direction = j.take_along_axis(logn, heading[..., None], -1)[..., 0]
    entropy = -(j.exp(logm) * logm).sum(-1) - (j.exp(logn) * logn).sum(-1).mean(-1)
    return action + direction.mean(-1), entropy


def rollout(net, points, key, stock=40., method="ppo", train=False, tape=False, agents=2, explain=False):
    batch = len(points)

    def tick(state, k):
        ka, kb = jax.random.split(k)
        if method == "random":
            category = jax.random.randint(ka, (batch,), 0, 2**agents)
            heading = jax.random.randint(kb, (batch, agents), 0, 8)
        elif method == "rule":
            category, heading = rule(*jax.vmap(observe)(state, points))
        elif method == "ppo":
            obs = Observation(*jax.vmap(observe)(state, points), jax.vmap(raster)(state, points))
            modes, directions, value = predict(net, obs)
            if train:
                category = jax.random.categorical(ka, modes)
                heading = jax.random.categorical(kb, directions)
            else:
                category, heading = modes.argmax(-1), directions.argmax(-1)
        else:
            raise ValueError(method)
        nxt, reward = jax.vmap(step)(state, points, category, heading)
        data = nxt if tape else None
        if explain:
            data = nxt, heading, category
        if train:
            logp, _ = likelihood(modes, directions, category, heading)
            data = Sample(obs, category, heading, logp, value, reward, encode(state.pos), encode(nxt.pos))
        return nxt, data

    initial = reset(agents, points.shape[1], stock)
    start = jax.tree.map(lambda z: j.broadcast_to(z, (batch, *z.shape)), initial)
    end, data = jax.lax.scan(tick, start, jax.random.split(key, HORIZON))
    return jax.vmap(metrics)(end, points), data


def loss(net, sample, advantage, returns, cfg):
    modes, directions, value = predict(net, sample.obs)
    logp, entropy = likelihood(modes, directions, sample.category, sample.heading)
    ratio = j.exp(logp - sample.logp)
    policy = -j.minimum(advantage * ratio, advantage * j.clip(ratio, .9, 1.1)).mean()
    clipped = sample.value + j.clip(value - sample.value, -.1, .1)
    critic = .5 * j.maximum((value - returns) ** 2, (clipped - returns) ** 2).mean()
    target, direction = rule(sample.obs.feature, sample.obs.candidate)
    imitation = -likelihood(modes, directions, target, direction)[0].mean()
    total = policy + .1 * critic - .01 * entropy.mean() + cfg.imitation * imitation
    return total, j.array([policy, critic, imitation, entropy.mean()])


def episodic_novelty(end):
    """Count visits by worker and episode, in temporal order."""
    workers = end.shape[1] * end.shape[2]
    index = j.arange(workers)

    def tick(count, location):
        key = location.reshape(-1)
        count = count.at[index, key].add(1)
        return count, jax.lax.rsqrt(count[index, key]).reshape(location.shape)

    _, weight = jax.lax.scan(tick, j.zeros((workers, 441)), end)
    return weight.mean(-1)


def build(cfg):
    steps = cfg.epochs * cfg.minibatches
    opt = optimizer(cfg.lr, steps * cfg.rounds)
    net, emd = make_actor(cfg.seed), make_emd(cfg.seed)
    count = HORIZON * cfg.worlds

    @jax.jit
    def update(state, points, key):
        ka, kb = jax.random.split(key)
        _, trace = rollout(state[0], points, ka, cfg.stock, train=True)
        # Freeze intrinsic returns at collection time, even during later PPO epochs.
        bonus = cfg.eta * curiosity(state[2], trace.start, trace.end, trace.heading)
        if cfg.stabilized:
            # Avoid paying repeatedly for draws at a depleted site. Intrinsic
            # reward is bounded below the smallest useful external milestone.
            moving = (trace.start != trace.end).mean(-1)
            bonus = j.minimum(bonus, .2) * episodic_novelty(trace.end) * moving
            diagonal = j.take_along_axis(trace.obs.candidate[..., 1], trace.heading[..., None], -1)
            cost = .08 * diagonal.mean((-2, -1))
        else:
            cost = 0.
        rewards = j.clip(trace.reward + bonus - cost, -5., 10.)
        advantage = gae(rewards, trace.value, gamma=.99, lam=.95)
        returns = advantage + trace.value
        norm = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
        flat = jax.tree.map(lambda x: x.reshape((count, *x.shape[2:])), (trace, norm, returns))
        orders = jax.vmap(lambda k: jax.random.permutation(k, count))(jax.random.split(kb, cfg.epochs))

        def learn(carry, indices):
            params, internal, predictor, aux = carry
            batch = jax.tree.map(lambda x: x[indices], flat)
            (_, losses), grad = jax.value_and_grad(loss, has_aux=True)(params, *batch, cfg)
            updates, internal = opt.update(grad, internal, params)

            def auxiliary(model):
                sample = batch[0]
                return 2. * curiosity(model, sample.start, sample.end, sample.heading).mean()

            # Separate optimiser states keep gradient clipping of the predictor
            # independent from the PPO policy. Train it in both paired variants.
            value, g = jax.value_and_grad(auxiliary)(predictor)
            if cfg.stabilized:
                # Fix the random lookup table so the target representation
                # cannot minimise the auxiliary objective by collapsing.
                g = {**g, "embedding": j.zeros_like(g["embedding"])}
            changes, aux = opt.update(g, aux, predictor)
            updated = optax.apply_updates(params, updates), internal, optax.apply_updates(predictor, changes), aux
            return updated, j.concatenate((losses, j.array([value / 2.])))

        result, losses = jax.lax.scan(learn, state, orders.reshape((steps, -1)))
        summary = j.concatenate((losses.mean(0), j.array([bonus.mean(), trace.reward.mean()])))
        return result, summary

    return (net, opt.init(net), emd, opt.init(emd)), update
