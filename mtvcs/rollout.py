"""Synchronized vector actors with optional one-update parameter lag."""

import jax
import jax.numpy as j

from . import agent, world


def start(tasks):
    return (jax.vmap(world.reset)(tasks), *agent.initial(len(tasks.amount)))


def reserve_scores(logits, x, valid):
    """Deployment variant, return to charge below 20% and finish a charge to 80%."""
    gain, charge, range_, level = x[..., 0], x[..., 9], 5 * x[..., 8], x[..., 6]
    stationary = x[..., 10]
    at_station = charge[..., 12:13] > 0
    recovery = (level < 0.2) | (at_station & (level < 0.8))
    # Holding position once inside a station saves flight energy.
    home = j.where(charge > 0, 15 + 15 * stationary, -12 * range_)
    utility = 3 * x[..., 1] + 3 * gain + 0.5 * x[..., 2] + 1.2 * x[..., 3]
    # Reduce idle loops at depleted points, but keep waiting legal.
    idle = 4.0 * stationary * (gain <= 1e-7)
    updated = j.where(recovery, home, logits + utility - idle)
    return j.where(valid, updated, -1e8)


def conserve(logits, x, valid, task, state):
    """Stay to finish productive contacts and park after 90% of mass is collected."""
    distance = x[..., 11]
    productive = (x[..., 0] > 0.01) & (distance == 0)
    adjusted = 0.5 * logits - 2.5 * distance + 5.0 * productive - 2.0 * (distance == 0)
    scores = reserve_scores(adjusted, x, valid)
    parked = state.left.sum(-1) <= 0.1 * task.amount.sum(-1)
    return j.where(parked[:, None, None], j.where((distance == 0) & valid, 0.0, -1e8), scores)


def act(params, tasks, runner, keys, method="learned"):
    states, hc, previous = runner
    guided = method in ("routed", "route_rule")
    obs, geo = jax.vmap(lambda t, s: agent.observe(t, s, guided))(tasks, states)
    _frame, features, valid = obs
    if method in ("learned", "mode", "assisted", "efficient", "routed"):
        hc, logits = agent.forward(params, hc, (*obs, previous))
        if method == "assisted":
            logits = reserve_scores(logits, features, valid)
        elif method == "efficient":
            logits = conserve(logits, features, valid, tasks, states)
    elif method == "route_rule":
        logits = j.where(valid, features[..., 13], -1e8)
    elif method == "idle_rules":
        logits = conserve(j.zeros(valid.shape), features, valid, tasks, states)
    elif method == "rules":
        logits = reserve_scores(j.zeros(valid.shape), features, valid)
    elif method == "random":
        logits = j.zeros(valid.shape)
    elif method == "legal":
        logits = j.where(valid, 0.0, -1e8)
    elif method == "greedy":
        # Highest immediate collectable mass, then smallest motion cost.
        logits = j.where(valid, features[..., 0] - 0.0001 * features[..., 11], -1e8)
    elif method == "frontier":
        gain = features[..., 0] + 0.01 * features[..., 2] + 0.3 * features[..., 3]
        score = j.where(features[..., 6] < 0.2, -features[..., 8], gain)
        logits = j.where(valid, score, -1e8)
    else:
        raise ValueError(method)
    noise = (
        jax.vmap(lambda k: jax.random.gumbel(k, (2, 25)))(keys)
        if method not in ("mode", "greedy", "frontier")
        else 0.0
    )
    action = j.argmax(logits + noise, axis=-1)
    nxt, raw, done = jax.vmap(world.transition)(tasks, states, action, geo)
    return (nxt, hc, agent.previous(action, raw)), ((*obs, previous), logits, action, raw, done)


def collect(params, tasks, runner, key, steps, shaping, routed=False):
    def potential(s):
        metrics = jax.vmap(world.metrics)(tasks, s)
        mass = (tasks.amount - s.left).sum(-1)
        return (
            50 * metrics["collection"] * metrics["fair"]
            + 0.5 * mass
            - 0.25 * (s.used.sum(-1) - mass) * 10
        )

    def tick(state, key):
        before = state[0]
        new, data = act(params, tasks, state, jax.random.split(key, len(before.pos)), "routed" if routed else "learned")
        obs, logits, action, raw, done = data
        if routed == 2:
            # Source reward gives credit for repeatedly re-entering a station.
            # Differentiate action costs from unavoidable sensing expenditure.
            gained = (before.left - new[0].left).sum(-1)
            distance = ((new[0].used - before.used).sum(-1) - gained) * 10.
            reward = 2 * gained - distance + .01 * raw
        else:
            reward = 0.1 * raw + shaping * (potential(new[0]) - potential(before))
        active = (before.energy > world.EPS).any(-1)
        return new, (obs, logits, action, reward, done, active)

    end, (obs, logits, action, reward, done, active) = jax.lax.scan(
        tick, runner, jax.random.split(key, steps)
    )
    observed, _ = jax.vmap(lambda t, s: agent.observe(t, s, routed))(tasks, end[0])
    obs = jax.tree.map(lambda x, y: j.concatenate((x, y[None])), obs, (*observed, end[2]))
    return end, (runner[1], obs, logits, action, reward, done, active)


def evaluator(method="learned", trace=False):
    @jax.jit
    def run(p, tasks, keys):
        initial = start(tasks)

        def tick(runner, t):
            key = jax.vmap(lambda k: jax.random.fold_in(k, t))(keys)
            # Per-episode keys keep actions paired independently of batch size.
            new, (_, _, action, raw, _) = act(p, tasks, runner, key, method)
            return new, (raw, (new[0], action) if trace else None)

        end, (rewards, tape) = jax.lax.scan(tick, initial, j.arange(world.HORIZON))
        out = jax.vmap(world.metrics)(tasks, end[0])
        out["reward"] = rewards.sum(0)
        if trace:
            return out, (initial[0], *tape)
        return out

    return run
