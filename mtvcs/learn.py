"""IMPALA-style off-policy corrections, task-indexed PopArt and pixel control."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as j
import optax

from . import agent, rollout, world


@dataclass(frozen=True)
class Training:
    tasks: str = "transfer"
    seed: int = 1
    updates: int = 6000
    batch: int = 32
    unroll: int = 20
    learning_rate: float = 0.0006
    entropy: float = 0.025
    pixel: float = 0.1
    shaping: float = 1.0
    lag: int = 1
    popart: int = 1
    every: int = 200
    validation: int = 8
    routed: int = 0

    def __post_init__(self):
        if (
            min(self.updates, self.batch, self.unroll, self.every, self.validation, self.learning_rate)
            <= 0
            or world.HORIZON % self.unroll
        ):
            raise ValueError("Positive training schedule and unroll dividing 400 required")
        if (
            self.tasks not in ("single", "transfer", "all")
            or self.lag not in (0, 1)
            or self.popart not in (0, 1)
            or self.routed not in (0, 1, 2)
        ):
            raise ValueError("Invalid training configuration")

    @property
    def levels(self):
        return {"transfer": 14, "all": 20, "single": 1}[self.tasks]


class PopArt(NamedTuple):
    mean: jax.Array
    second: jax.Array

    @property
    def std(self):
        return j.sqrt(j.clip(self.second - self.mean**2, 0.1**2, 100**2))


def rescale(p, old, ids, target, active):
    """EMA statistics by task, preserving all unnormalized critic predictions."""
    mask = jax.nn.one_hot(ids, 20)
    count = active.astype(j.float32).sum(0) @ mask
    rate = j.where(count > 0, 0.02, 0.0)

    def moment(prev, x):
        batch = (x * active).sum(0) @ mask
        return prev + rate * (batch / j.maximum(count, 1) - prev)

    new = PopArt(moment(old.mean, target), moment(old.second, target**2))
    w, b = p["baseline"]
    head = (w * (old.std / new.std), (old.std * b + old.mean - new.mean) / new.std)
    return dict(p, baseline=head), new


def vtrace(reward, discount, value, logrho):
    """Time-major per-actor v-trace with rho and c both capped at one."""
    rho = j.exp(j.minimum(logrho, 0))
    delta = rho * (reward + discount * value[1:] - value[:-1])

    def accumulate(error, x):
        diff, factor = x
        error = diff + factor * error
        return error, error

    _, error = jax.lax.scan(accumulate, j.zeros_like(delta[0]), (delta, rho * discount), reverse=True)
    target = value[:-1] + error
    next_target = j.concatenate((target[1:], j.broadcast_to(value[-1:], target[:1].shape)))
    advantage = rho * (reward + discount * next_target - value[:-1])
    return jax.lax.stop_gradient((target, advantage))


def pixel_loss(p, h, frames, action, discount, active):
    q = agent.pixel_q(p, h)
    reward = agent.auxiliary(frames)[:, :, None, :]

    def backup(v, x):
        instant, gamma = x
        v = instant + gamma[:, None, None] * v
        return v, v

    _, target = jax.lax.scan(backup, q[-1].max(-1), (reward, discount), reverse=True)
    chosen = j.take_along_axis(q[:-1], action[..., None, None], axis=-1)[..., 0]
    sq = j.square(chosen - jax.lax.stop_gradient(target))
    return (sq.mean(2).sum(2) * active).sum() / j.maximum(active.sum(), 1)


def objective(p, pop, ids, trajectory, cfg, last_chunk):
    hc, obs, behavior, action, reward, done, active = trajectory

    def tick(carry, step):
        nxt, logits = agent.forward(p, carry, step)
        return nxt, (nxt[0], logits)

    _, (h, logits) = jax.lax.scan(tick, hc, obs)
    raw = agent.linear(p["baseline"], h)
    v = j.take_along_axis(raw, ids[None, :, None], axis=-1)[..., 0]
    std = pop.std[ids]
    value = v * std + pop.mean[ids]
    logp = jax.nn.log_softmax(logits[:-1])

    def selected(x):
        return j.take_along_axis(x, action[..., None], -1)[..., 0]

    log_ratio = selected(logp) - selected(jax.nn.log_softmax(behavior))
    discount = 0.95 * (~done)
    discount = discount.at[-1].set(j.where(last_chunk, 0.0, discount[-1]))
    targets, adv = vtrace(reward[..., None], discount[..., None], value[..., None], log_ratio)
    target = targets.mean(-1)

    def masked(x):
        return (x * active).sum() / j.maximum(active.sum(), 1)

    actor = masked(-(selected(logp) * adv / std[None, :, None]).mean(-1))
    critic = masked(j.square((target - value[:-1]) / std))
    entropy = masked(-(j.exp(logp) * logp).sum(-1).mean(-1))
    aux = pixel_loss(p, h, obs[0], action, discount, active) if cfg.pixel else j.array(0.0)
    total = actor + 0.25 * critic - cfg.entropy * entropy + cfg.pixel * aux
    if cfg.routed == 2:
        # Prefer staying at productive sites and shorter routes when the
        # guidance field offers several feasible moves. Preserve exploration.
        candidates = obs[1][:-1]
        productivity = candidates[..., 1] * candidates[..., 10]
        scores = candidates[..., 13] + 3 * productivity - 2.5 * candidates[..., 11]
        teacher = jax.nn.softmax(j.where(obs[2][:-1], scores, -1e8))
        total += .45 * masked(-(teacher * logp).sum(-1).mean(-1))
    return total, (
        target,
        {
            "actor": actor,
            "critic": critic,
            "entropy": entropy,
            "pixel": aux,
            "reward": masked(reward),
            "logratio": masked(j.abs(log_ratio).mean(-1)),
        },
    )


def indexed(all_tasks, ids):
    return jax.tree.map(lambda x: x[ids], all_tasks)


def build(cfg, tasks):
    params = agent.init(jax.random.key(cfg.seed))
    pop = PopArt(j.zeros(20), j.ones(20))
    opt = optax.chain(
        optax.clip_by_global_norm(4.0),
        optax.adam(optax.linear_schedule(cfg.learning_rate, cfg.learning_rate * 0.15, cfg.updates)),
    )
    ids = j.arange(cfg.batch) % cfg.levels
    runner = rollout.start(indexed(tasks, ids))
    chunks = world.HORIZON // cfg.unroll

    @jax.jit
    def update(state, key, index):
        p, behavior, pop, adam, ids, runner = state
        select, sample = jax.random.split(key)

        def fresh():
            chosen = jax.random.randint(select, (cfg.batch,), 0, cfg.levels)
            return chosen, rollout.start(indexed(tasks, chosen))

        ids, runner = jax.lax.cond(index % chunks == 0, fresh, lambda: (ids, runner))
        cur = indexed(tasks, ids)
        runner, tape = rollout.collect(behavior, cur, runner, sample, cfg.unroll, cfg.shaping, cfg.routed)

        def loss(x):
            return objective(x, pop, ids, tape, cfg, index % chunks == chunks - 1)

        (_, (target, stats)), grad = jax.value_and_grad(loss, has_aux=True)(p)
        changes, adam = opt.update(grad, adam, p)
        nxt = optax.apply_updates(p, changes)
        if cfg.popart:
            nxt, pop = rescale(nxt, pop, ids, target, tape[-1])
        return (nxt, p if cfg.lag else nxt, pop, adam, ids, runner), stats

    return (params, params, pop, opt.init(params), ids, runner), update
