"""Experience replay, TD target updates and supervised causal motion regression."""

from dataclasses import dataclass

import jax
import jax.numpy as j
import optax

from . import model, plan
from .world import GAMMA


@dataclass(frozen=True)
class Training:
    seed: int = 1
    cycles: int = 256
    warmup: int = 4
    batch: int = 4
    replay: int = 48
    updates: int = 32
    samples: int = 64
    every: int = 16
    target: int = 8
    validation: int = 16
    lr: float = 0.001
    depth: int = 2
    width: int = 5
    rank_bonus: float = 0.2
    robust_motion: float = 0.0

    def __post_init__(self):
        if (
            min(
                self.cycles,
                self.batch,
                self.replay,
                self.updates,
                self.samples,
                self.every,
                self.target,
                self.validation,
                self.depth,
                self.width,
                self.lr,
            )
            <= 0
            or not 0 <= self.warmup < self.cycles
            or self.robust_motion < 0
        ):
            raise ValueError("Invalid training configuration")


def loss(w, p, target, transition, robust_motion=0.0):
    s, nxt, reward, done = transition
    estimate = model.value(w, p["value"], s)
    bootstrap = model.value(w, target, nxt)
    td = reward + GAMMA * j.where(done, 0.0, bootstrap) - estimate
    prediction = model.motion(w, p["motion"], s)
    error = (prediction - nxt.people) / w.site.stride
    if robust_motion:
        # More than half of observed displacements are zero. Penalize small
        # errors quadratically but cap the gradient from isolated long jumps.
        regression = 2 * optax.huber_loss(error, delta=robust_motion)
    else:
        regression = j.square(error)
    return j.square(td), regression.mean() * 100


def build(w, cfg, xy):
    p = model.init(jax.random.key(cfg.seed), gated=bool(cfg.robust_motion))
    opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(cfg.lr))
    h = len(xy) - 1
    size = cfg.batch * h
    empty = w.reset(xy[0], jax.random.key(0), 0.0)
    buffer = jax.tree.map(
        lambda a: j.zeros((cfg.replay * size,) + a.shape, a.dtype),
        (empty, empty, j.array(0.0), j.array(False)),
    )

    def objective(params, target, transitions):
        td, flow = jax.vmap(lambda data: loss(w, params, target, data, cfg.robust_motion))(transitions)
        return td.mean() + flow.mean(), (td.mean(), flow.mean())

    def collect(p, key, epsilon):
        scores, (states, _actions, nxt, reward, _info) = plan.episode(
            w, p, xy, key, 1.0, epsilon, cfg.depth, cfg.width, cfg.rank_bonus, tape=True
        )
        return scores, (states, nxt, reward, j.arange(h) == h - 1)

    @jax.jit
    def train(state, key, cycle):
        params, target, adam, replay = state
        epsilon = j.where(cycle <= cfg.warmup, 1.0, j.maximum(0.1, 0.5 - 0.5 * cycle / cfg.cycles))
        keys = jax.random.split(key, cfg.batch + 1)
        scores, data = jax.vmap(collect, (None, 0, None))(params, keys[1:], epsilon)
        offset = (cycle - 1) % cfg.replay * size
        replay = jax.tree.map(
            lambda arr, new: jax.lax.dynamic_update_slice_in_dim(
                arr, new.reshape((size,) + new.shape[2:]), offset, axis=0
            ),
            replay,
            data,
        )
        indices = jax.random.randint(
            keys[0], (cfg.updates, cfg.samples), 0, j.minimum(cycle, cfg.replay) * size
        )

        def step(pair, idx):
            params, adam = pair
            batch = jax.tree.map(lambda a: a[idx], replay)
            (_, losses), grads = jax.value_and_grad(objective, has_aux=True)(params, target, batch)
            changes, adam = opt.update(grads, adam, params)
            params = optax.apply_updates(params, changes)
            return (params, adam), losses

        (params, adam), (td, flow) = jax.lax.scan(step, (params, adam), indices)
        target = jax.lax.cond(cycle % cfg.target == 0, lambda: params["value"], lambda: target)
        return (params, target, adam, replay), {
            "td": td.mean(),
            "motion": flow.mean(),
            "train_aoi": scores["aoi"].mean(),
            "epsilon": epsilon,
        }

    return (p, p["value"], opt.init(p), buffer), train
