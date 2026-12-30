"""Time scans, per-world metrics and deterministic paired rollouts."""

import jax
import jax.numpy as j

from . import policy


def summarize(world, end, steps):
    stats = jax.tree.map(j.mean, steps)
    stats["energy"] = steps["energy"].sum()
    stats["recharged"] = steps["recharged"].sum()
    stats["charging"] = steps["charging"].sum()
    stats["depleted"] = (end.energy <= 0).sum().astype(j.float32)
    stats["remaining"] = end.energy.mean() / world.c.battery
    stats["coverage_freshness"] = stats["coverage"] * stats["freshness"]
    stats["response"] = end.served.sum() / max(1, world.e)
    stats["delay"] = end.wait.sum() / max(1, world.e)
    stats["served_delay"] = (end.wait * end.served).sum() / j.maximum(1, end.served.sum())
    # Penalize censored response times as well as misses. Larger is better.
    stats["score"] = (
        -stats["weighted_aoi"] - 0.3 * stats["delay"] + 8 * stats["response"] - 0.002 * stats["energy"]
    )
    return stats


def scenario(w, key):
    """One canonical key split for rollouts and geometric reachability checks."""
    initial, noise = jax.random.split(key)
    return w.reset(initial), noise


def evaluate(w, method="learned", trace=False):
    def run(params, key):
        start, k1 = scenario(w, key)

        def tick(s, t):
            options = w.options(s)
            obs = policy.observe(w, s, options)
            noise = jax.random.gumbel(jax.random.fold_in(k1, t), options[1].shape)
            mask = policy.control_mask(w, s, options)
            act = policy.decide(method, params, obs, mask, noise)
            nxt, _, _, stats, links, relay = w.advance(s, act, options)
            return nxt, (stats, (nxt, act, links, relay) if trace else None)

        end, (stats, tape) = jax.lax.scan(tick, start, j.arange(w.c.horizon))
        if trace:
            return summarize(w, end, stats), (start, stats, tape)
        return summarize(w, end, stats)

    return run


def paired_keys(seed, n):
    return jax.vmap(lambda i: jax.random.fold_in(jax.random.key(seed), i))(j.arange(n))


def validator(w, batch):
    keys = paired_keys(80317, batch)
    fn = jax.vmap(evaluate(w), (None, 0))

    @jax.jit
    def validate(params):
        return jax.tree.map(j.mean, fn(params, keys))

    return validate
