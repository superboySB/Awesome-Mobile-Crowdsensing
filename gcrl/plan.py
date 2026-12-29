"""Batched beam search, causal prediction and exact simulation for evaluation."""

import jax
import jax.numpy as j

from . import model
from .world import GAMMA


def shortlist(w, s, people, rank_bonus):
    """Fast pre-ranking over the full joint action space."""
    pos = s.pos + w.moves
    near = j.square(pos[:, :, None] - people).sum(-1).min(1)
    age = j.where(near <= w.radius**2, 1.0, s.age + 1)
    reward = (s.age - age).mean(-1) - 3 * w.cost.sum(-1) / 359640
    distance = j.sqrt(near) / w.site.stride
    # Favor approaches to old, distant users in the presence of coverage ties.
    rank = reward - rank_bonus * (age * distance).mean(-1)
    return rank, reward


def search(w, p, start, remaining, depth, width, rank_bonus, predict=True, critic=True):
    """Select the best path under the mean of bootstrapped 1...depth returns."""
    beam = jax.tree.map(lambda x: x[None], start)
    first = j.zeros(1, j.int32)
    discounted = boot = j.zeros(1)
    best = j.array(0, j.int32)
    width = min(width, len(w.moves))
    for t in range(depth):
        predicted = jax.vmap(lambda s: model.motion(w, p["motion"], s) if predict else s.people)(beam)
        rank, _ = jax.vmap(lambda s, h: shortlist(w, s, h, rank_bonus))(beam, predicted)
        scores = discounted[:, None] + GAMMA**t * rank
        ids = jax.lax.top_k(scores.reshape(-1), width)[1]
        parent, action = ids // len(w.moves), ids % len(w.moves)
        first = first[parent] if t else action
        beam, reward, _ = jax.vmap(w.step)(
            jax.tree.map(lambda a, parent=parent: a[parent], beam), action, predicted[parent]
        )
        discounted = discounted[parent] + GAMMA**t * reward
        v = jax.vmap(lambda s: model.value(w, p["value"], s))(beam) if critic else 0.0
        boot = boot[parent] + discounted + j.where(t + 1 < remaining, GAMMA ** (t + 1) * v, 0.0)
        best = j.where(t < remaining, first[j.argmax(boot)], best)
    return best


def episode(w, p, xy, key, jitter, epsilon, depth, width, rank_bonus, method="gcrl", tape=False):
    k0, k1 = jax.random.split(key)
    start = w.reset(xy[0], k0, jitter)
    horizon = len(xy) - 1

    def step(s, t):
        ka, kb = jax.random.split(jax.random.fold_in(k1, t))
        random = jax.random.randint(ka, (), 0, len(w.moves))
        if method == "random":
            chosen = random
        elif method == "hover":
            chosen = 0
        elif method == "greedy":
            chosen = j.argmax(shortlist(w, s, s.people, 0.0)[1])
        else:
            chosen = search(
                w,
                p,
                s,
                horizon - t,
                depth,
                width,
                rank_bonus,
                predict=method not in ("static", "beam"),
                critic=method not in ("no_value", "beam"),
            )
        action = j.where(jax.random.uniform(kb) < epsilon, random, chosen)
        nxt, reward, info = w.step(s, action, xy[t + 1])
        return nxt, (reward, info, (nxt, action) if tape else None)

    end, (reward, info, choices) = jax.lax.scan(step, start, j.arange(horizon))
    summary = {
        "aoi": info["aoi"].mean(),
        "final_aoi": end.age.mean(),
        "energy": info["energy"].sum(),
        "coverage": info["coverage"].mean(),
        "collection": info["collection"].mean(),
        "return_": (reward * GAMMA ** j.arange(horizon)).sum(),
    }
    if not tape:
        return summary
    nxt, action = choices
    prev = jax.tree.map(lambda a, b: j.concatenate((a[None], b[:-1])), start, nxt)
    return summary, (prev, action, nxt, reward, info)
