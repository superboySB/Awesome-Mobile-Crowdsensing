"""Off-policy learning with frozen target logits and cyclic experience reuse."""

from copy import copy
from dataclasses import dataclass, replace

import jax
import jax.numpy as j
import optax

from . import network, rollout
from .scene import HORIZON


@dataclass(frozen=True)
class Training:
    seed: int = 1
    blocks: int = 600
    batch: int = 12
    visits: int = 3
    slots: int = 4
    heads: int = 4
    target: int = 1
    pixel: float = 0.1
    lr: float = 0.0007
    entropy: float = 0.01
    every: int = 20
    validation: int = 32
    layouts: int = 1
    gain_bias: float = 0.0

    def __post_init__(self):
        if not 1 <= self.layouts <= 64:
            raise ValueError("Choose 1 to 64 training layouts")
        if (
            min(self.blocks, self.batch, self.visits, self.slots, self.lr, self.every, self.validation)
            <= 0
        ):
            raise ValueError("Invalid schedule")
        if HORIZON % self.slots or self.heads not in (0, 1, 2, 4, 8) or self.target not in (0, 1):
            raise ValueError("Check slots, attention heads and clipping flag")


def vtrace(logdiff, reward, discount, value):
    rho = j.exp(j.minimum(logdiff, 0.0))
    shared = rho.mean(-1)
    delta = shared * (reward + discount * value[1:] - value[:-1])

    def accumulate(v, x):
        error, coef = x
        v = error + coef * v
        return v, v

    _, correction = jax.lax.scan(
        accumulate, j.zeros_like(value[0]), (delta, 0.995 * discount * shared), reverse=True
    )
    target = value[:-1] + correction
    next_v = j.concatenate((target[1:], value[-1:]))
    adv = rho * (reward + discount * next_v - value[:-1])[..., None]
    return jax.lax.stop_gradient((target, adv))


def conservative(live, worker, target, adv):
    # The frozen denominator is held across all visits to a given rollout.
    target_ratio = j.exp(j.minimum(worker - target, j.log(2.0)))
    ratio = target_ratio * j.exp(j.clip(live - worker, -20, 20))
    return j.minimum(ratio * adv, ratio.clip(0.6, 1.4) * adv)


def pixel_loss(p, h, images, action, discount):
    q = network.pixel(p, h, action.shape[-1])
    reward = network.changes(images)[:, :, None, :]

    def tick(v, x):
        r, d = x
        v = r + d[:, None, None] * v
        return v, v

    _, targets = jax.lax.scan(tick, q[-1].max(-1), (reward, discount), reverse=True)
    selected = j.take_along_axis(q[:-1], action[..., None, None], -1)[..., 0]
    return j.square(selected - jax.lax.stop_gradient(targets)).mean(-2).sum(-1)


def objective(p, data, cfg):
    obs, action, worker, frozen, reward, done, active = data
    logits, value, h = rollout.evaluate_network(p, obs, cfg.heads)
    live = rollout.chosen(logits[:-1], action)
    discount = 0.99 * (~done)
    target, adv = vtrace(live - worker, (reward / 10).clip(-1, 1), discount, value)
    surrogate = conservative(live, worker, frozen, adv) if cfg.target else adv * live

    def mean(x):
        return (x * active).sum() / j.maximum(active.sum(), 1)

    actor = -mean(surrogate.mean(-1))
    critic = 0.5 * mean(j.square(target - value[:-1]))
    logp = jax.nn.log_softmax(logits[:-1])
    entropy = -mean((j.exp(logp) * logp).sum(-1).mean(-1))
    pixel = mean(pixel_loss(p, h, obs[0], action, discount)) if cfg.pixel else j.array(0.0)
    total = actor + critic + cfg.pixel * pixel - cfg.entropy * entropy
    return total, {
        "policy": actor,
        "value": critic,
        "entropy": entropy,
        "pixel": pixel,
        "drift": mean(j.abs(live - worker).mean(-1)),
        "reward": mean(reward),
    }


def layout_bank(game, count):
    """Cache the matching obstruction grid and propagation table for every layout."""
    variants = [game] + [
        type(game)(replace(game.c, terrain_seed=game.c.terrain_seed + i)) for i in range(1, count)
    ]
    return tuple(
        j.stack([getattr(env, name) for env in variants]) for name in ("wall", "occupied", "snr")
    )


def select_layout(game, bank, index):
    env = copy(game)
    env.wall, env.occupied, env.snr = (v[index] for v in bank)
    return env


def build(game, cfg):
    bank = layout_bank(game, cfg.layouts) if cfg.layouts > 1 else None
    p = network.init(jax.random.key(cfg.seed), game.c.drones, cfg.gain_bias)
    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(optax.linear_schedule(cfg.lr, 0.15 * cfg.lr, cfg.blocks * cfg.visits * cfg.slots)),
    )
    steps = HORIZON // cfg.slots

    def learn(state, data):
        p, adam, _worker = state
        (_, terms), grad = jax.value_and_grad(lambda x: objective(x, data, cfg), has_aux=True)(p)
        update, adam = opt.update(grad, adam, p)
        return (optax.apply_updates(p, update), adam, p), terms

    @jax.jit
    def block(state, key):
        # A round fills one slot, updates once, then moves to the next slot.
        # Later passes revisit these exact samples in the same cyclic order.
        frozen = state[0]
        domain = game
        if bank is not None:
            k0, k1, key = jax.random.split(key, 3)
            # Rehearse the deployment layout on 1/3 of blocks.
            index = j.where(
                jax.random.uniform(k0) < 1.0 / 3, 0, jax.random.randint(k1, (), 1, cfg.layouts)
            )
            domain = select_layout(game, bank, index)
        starts = jax.vmap(domain.reset)(jax.random.split(key, cfg.batch))

        def insert(carry, i):
            state, env = carry
            keys = jax.random.split(jax.random.fold_in(key, i + 100), cfg.batch)
            env, tape = rollout.rollout(
                domain, state[2], frozen, cfg.heads, env, keys, steps, i == cfg.slots - 1
            )
            state, terms = learn(state, tape)
            return (state, env), (tape, terms)

        (state, _), (buffer, terms) = jax.lax.scan(insert, (state, starts), j.arange(cfg.slots))

        def revisit(state, _):
            return jax.lax.scan(learn, state, buffer)

        if cfg.visits > 1:
            state, extra = jax.lax.scan(revisit, state, None, length=cfg.visits - 1)
            means = jax.tree.map(
                lambda x, y: (x.sum() + y.sum()) / (cfg.visits * cfg.slots), terms, extra
            )
        else:
            means = jax.tree.map(j.mean, terms)
        return state, means

    return (p, opt.init(p), p), block
