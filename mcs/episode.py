"""Time scans, per-world metrics and deterministic paired rollouts."""
import jax
import jax.numpy as j

from . import policy


def summarize(world, end, steps):
    stats = jax.tree.map(j.mean, steps)
    stats["energy"] = steps["energy"].sum()
    stats["remaining"] = end.energy.mean() / world.c.battery
    stats["coverage_freshness"] = stats["coverage"] * stats["freshness"]
    stats["response"] = end.served.sum() / max(1, world.e)
    stats["delay"] = end.wait.sum() / max(1, world.e)
    stats["served_delay"] = (end.wait * end.served).sum() / j.maximum(1, end.served.sum())
    # Penalize censored response times as well as misses. Larger is better.
    stats["score"] = (-stats["weighted_aoi"] - .3 * stats["delay"]
                      + 8 * stats["response"] - .002 * stats["energy"])
    return stats


def evaluate(w, method="learned", trace=False):
    def run(params, key):
        k0, k1 = jax.random.split(key)
        start = w.reset(k0)

        def tick(s, t):
            options = w.options(s)
            obs = policy.observe(w, s, options)
            noise = jax.random.gumbel(jax.random.fold_in(k1, t), options[1].shape)
            act = policy.decide(method, params, obs, options[1], noise)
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
