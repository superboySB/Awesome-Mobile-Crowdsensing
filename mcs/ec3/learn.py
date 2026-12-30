"""Multi-agent deterministic policy gradients with aligned n-step replay."""
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as j
import optax

from mcs.learn import optimizer
from mcs.policy import network

from .policy import WIDTH, actor, edge_policy, episode, make_actor, mlp
from .vision import PIXELS
from .world import HORIZON

GAMMA = .95
N = 5


@dataclass(frozen=True)
class Train:
    seed: int = 23
    rounds: int = 400
    worlds: int = 16
    batches: int = 96
    batch_size: int = 256
    history: int = 4
    every: int = 10
    actor_lr: float = .0001
    critic_lr: float = .0008
    link_range: float = 8.
    link_weight: float = 0.
    imitation: float = .4
    cnn: int = 0
    nstep: int = 5
    alpha: float = .5
    local: int = 0

    def __post_init__(self):
        if self.local not in (0, 1) or (self.local and self.cnn != 2):
            raise ValueError("The local guidance requires both observation scales")
        if self.cnn not in (0, 1, 2) or not 1 <= self.nstep <= HORIZON or not 0 <= self.alpha <= 1:
            raise ValueError("Expected cnn in {0,1,2}, nstep in [1,500] and alpha in [0,1]")
        if min(self.rounds, self.worlds, self.batches, self.history, self.batch_size, self.every) < 1:
            raise ValueError("All training counts must be positive")
        if min(self.actor_lr, self.critic_lr, self.link_range) <= 0 or min(self.link_weight, self.imitation) < 0:
            raise ValueError("Invalid learning rates or radio settings")


class Replay(NamedTuple):
    obs: jax.Array
    act: jax.Array
    ret: jax.Array
    nxt: jax.Array
    discount: jax.Array


class State(NamedTuple):
    actor: tuple
    critic: tuple
    target_actor: tuple
    target_critic: tuple
    pi_opt: tuple
    q_opt: tuple
    buffer: Replay
    priority: jax.Array


def nstep(obs, act, reward, n=N):
    """Accumulate within a single episode. Drop the bootstrap at the horizon."""
    t = j.arange(len(obs))
    padded = j.pad(reward, ((0, n - 1), (0, 0)))
    ret = sum(GAMMA**i * padded[i:i+len(obs)] for i in range(n))
    nxt = obs[j.minimum(t + n, len(obs) - 1)]
    discount = j.where(t + n < len(obs), GAMMA**n, 0.)
    return Replay(obs, act, ret, nxt, discount)


def sample(priority, key, count, beta):
    """Stratified proportional replay with normalized importance weights."""
    cumulative = j.cumsum(priority)
    u = (j.arange(count) + jax.random.uniform(key, (count,))) / count
    indexes = j.searchsorted(cumulative, u * cumulative[-1], side="right")
    indexes = j.minimum(indexes, j.count_nonzero(priority) - 1)
    weights = priority[indexes] ** (-beta)
    return indexes, weights / weights.max()


def qvalue(net, obs, actions):
    """Each centralized critic receives both observations and the joint command."""
    n = len(obs)
    states = j.broadcast_to(obs[..., :WIDTH].reshape(n, 1, -1), (n, 2, WIDTH * 2))
    features = j.concatenate((states, actions.reshape(n, 2, 4)), axis=-1)
    return jax.vmap(mlp, (0, 1), out_axes=1)(net, features)[..., 0]


def joint(action):
    return j.broadcast_to(action[:, None], (len(action), 2, 2, 2))


def build(cfg):
    pi = make_actor(cfg.seed, cfg.cnn)
    keys = jax.random.split(jax.random.key(cfg.seed + 1), 2)
    q = jax.vmap(lambda k: network(k, (WIDTH * 2 + 4, 96, 96, 1), 1.))(keys)
    steps = cfg.rounds * cfg.batches
    pi_opt = optimizer(cfg.actor_lr, steps)
    q_opt = optimizer(cfg.critic_lr, steps)
    block = cfg.worlds * HORIZON
    capacity = block * cfg.history
    x = j.zeros((capacity, 2, WIDTH + PIXELS * cfg.cnn))
    replay = Replay(x, j.zeros((capacity, 2, 2)), j.zeros((capacity, 2)), x, j.zeros(capacity))
    start = State(pi, q, pi, q, pi_opt.init(pi), q_opt.init(q), replay, j.zeros(capacity))

    def learn(carry, key):
        pi, q, tpi, tq, p_opt, c_opt, priority, storage, beta = carry
        idx, weight = sample(priority, key, cfg.batch_size, beta)
        batch = jax.tree.map(lambda z: z[idx], storage)
        boot = qvalue(tq, batch.nxt, joint(actor(tpi, batch.nxt)))
        target = batch.ret + batch.discount[:, None] * boot

        def q_loss(net):
            td = qvalue(net, batch.obs, joint(batch.act)) - target
            return (td**2 * weight[:, None]).mean(), td

        (loss, td), dq = jax.value_and_grad(q_loss, has_aux=True)(q)
        updates, c_opt = q_opt.update(dq, c_opt)
        q = optax.apply_updates(q, updates)

        def actor_loss(net):
            predicted = actor(net, batch.obs)
            # Replace only agent i's own command at critic i. Partners use replay.
            actions = j.where(j.eye(2, dtype=bool)[None, :, :, None],
                              predicted[:, None], batch.act[:, None])
            values = qvalue(q, batch.obs, actions)
            anchor = ((edge_policy(batch.obs) - predicted)**2).mean()
            return -values.mean() + .001 * (predicted**2).mean() + cfg.imitation * anchor

        pi_loss, dp = jax.value_and_grad(actor_loss)(pi)
        updates, p_opt = pi_opt.update(dp, p_opt)
        pi = optax.apply_updates(pi, updates)
        tpi = optax.incremental_update(pi, tpi, .01)
        tq = optax.incremental_update(q, tq, .01)
        # A repeated index has identical data and TD error in this synchronous batch.
        priority = priority.at[idx].set((j.abs(td).max(-1) + .05) ** cfg.alpha)
        return (pi, q, tpi, tq, p_opt, c_opt, priority, storage, beta), (loss, pi_loss)

    @jax.jit
    def update(state, scenes, epoch):
        key = jax.random.fold_in(jax.random.key(cfg.seed + 2), epoch)
        rollout_key, replay_key = jax.random.split(key)
        frac = epoch / cfg.rounds

        def collect(points, key):
            _, history = episode(points, state.actor, key, train=True, sigma=.3 - .25 * frac,
                                 link_range=cfg.link_range, link_weight=cfg.link_weight, local=cfg.local)
            return nstep(*history, n=cfg.nstep)

        samples = jax.vmap(collect)(scenes, jax.random.split(rollout_key, cfg.worlds))
        offset = (epoch % cfg.history) * block
        storage = jax.tree.map(
            lambda old, new: jax.lax.dynamic_update_slice_in_dim(
                old, new.reshape((block, *new.shape[2:])), offset, axis=0),
            state.buffer, samples)
        new_priority = j.full((block,), j.maximum(state.priority.max(), 1.))
        priority = jax.lax.dynamic_update_slice_in_dim(state.priority, new_priority, offset, axis=0)
        initial = (*state[:6], priority, storage, .4 + .6 * frac)
        trained, losses = jax.lax.scan(learn, initial, jax.random.split(replay_key, cfg.batches))
        return State(*trained[:6], storage, trained[6]), j.stack(losses).mean(1)

    return start, update
