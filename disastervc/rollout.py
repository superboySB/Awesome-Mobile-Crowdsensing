"""Vectorized workers. Complete, fixed-length batches are deterministic for episode keys."""

import jax
import jax.numpy as j

from . import network
from .scene import ACTIONS, HORIZON, metrics


def chosen(logits, actions):
    return j.take_along_axis(jax.nn.log_softmax(logits), actions[..., None], -1)[..., 0]


def act(game, p, heads, state, keys, method):
    obs, opt = jax.vmap(game.observe)(state)
    _frame, x, valid = obs
    if method in ("policy", "mode"):
        logits, _, _ = network.forward(p, obs, heads)
    elif method == "random":
        logits = j.zeros(valid.shape)
    elif method == "legal":
        logits = j.where(valid, 0.0, -1e8)
    elif method == "greedy":
        logits = j.where(valid, x[..., 0] / x[..., 7].clip(min=0.1), -1e8)
    elif method == "frontier":
        logits = j.where(valid, x[..., 0] + 0.45 * x[..., 2] + 0.07 * x[..., 4], -1e8)
    else:
        raise ValueError(method)
    if method in ("greedy", "frontier", "mode"):
        noise = 0.0
    else:
        noise = jax.vmap(lambda k: jax.random.gumbel(k, (game.c.drones, ACTIONS)))(keys)
    action = j.argmax(logits + noise, -1)
    nxt, reward, done = jax.vmap(game.step)(state, action, opt)
    active = (state.battery >= game.cost[0]).any(-1) & (state.remaining.sum(-1) > 1e-3)
    nxt = jax.tree.map(lambda x, y: jax.vmap(j.where)(active, x, y), nxt, state)
    data = (obs, action, chosen(logits, action), reward * active, done, active)
    return nxt, data


def rollout(game, p, target, heads, states, keys, steps, last):
    def step(state, t):
        return act(game, p, heads, state, jax.vmap(lambda k: jax.random.fold_in(k, t))(keys), "policy")

    nxt, (obs, action, logp, reward, done, active) = jax.lax.scan(step, states, j.arange(steps))
    done = done.at[-1].set(done[-1] | last)
    post, _ = jax.vmap(game.observe)(nxt)
    obs = jax.tree.map(lambda frames, final: j.concatenate([frames, final[None]]), obs, post)
    frozen = evaluate_network(target, obs, heads)[0]
    return nxt, (obs, action, logp, chosen(frozen[:-1], action), reward, done, active)


def evaluate_network(p, obs, heads):
    t, b = obs[0].shape[:2]
    flat = jax.tree.map(lambda x: x.reshape(t * b, *x.shape[2:]), obs)
    output = network.forward(p, flat, heads)
    return jax.tree.map(lambda x: x.reshape(t, b, *x.shape[1:]), output)


def evaluator(game, heads, method="policy", trace=False):
    @jax.jit
    def run(p, keys):
        starts = jax.vmap(game.reset)(keys)

        def tick(state, t):
            subkeys = jax.vmap(lambda k: jax.random.fold_in(k, t + 100))(keys)
            nxt, (_, actions, _, reward, _, _) = act(game, p, heads, state, subkeys, method)
            return nxt, (reward, (nxt, actions) if trace else None)

        end, (reward, tape) = jax.lax.scan(tick, starts, j.arange(HORIZON))
        result = jax.vmap(lambda s: metrics(game, s))(end)
        result["reward"] = reward.sum(0)
        if trace:
            return result, (starts, *tape)
        return result

    return run
