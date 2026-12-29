"""Shared candidate scorer and privileged team value features."""

import jax
import jax.numpy as j

from .world import DT, distance

WIDTH = 18


def network(key, widths, last_scale=0.04):
    keys = jax.random.split(key, len(widths) - 1)
    return tuple(
        (jax.nn.initializers.glorot_uniform()(k, (i, o)) * (last_scale if o == 1 else 1.0), j.zeros(o))
        for k, i, o in zip(keys, widths, widths[1:])
    )


def actor(seed):
    return network(jax.random.key(seed), (WIDTH, 16, 16, 1))


def apply(net, x):
    for w, b in net[:-1]:
        x = j.tanh(x @ w + b)
    return (x @ net[-1][0] + net[-1][1])[..., 0]


def dispatch(w, s):
    """Oldest calls get first pick. Reserve a ground response for distant calls."""
    d = w.c.drones
    free = s.energy > 0
    active = w.pending(s) > 0
    eta = distance(s.pos[:, None] - s.events) / (DT * w.speed[:, None])
    if w.mixed:
        reach = distance(s.pos[d:, None] - s.events)
        radius = w.c.relay + w.radius[0] - 100.0
        eta = eta.at[:d].add(j.maximum(0.0, reach.min(0) - radius) / 60.0)
    # Oldest first, break ties by estimated travel time. One job per vehicle.
    cost = j.where(free[:, None] & active, eta - s.wait[None] * 2.0, j.inf)

    def allocate(_, carry):
        cost, chosen = carry
        pick = j.argmin(cost)
        row, col = pick // w.e, pick % w.e
        chosen = chosen.at[row, col].set(chosen[row, col] | j.isfinite(cost[row, col]))
        return cost.at[row].set(j.inf).at[:, col].set(j.inf), chosen

    return jax.lax.fori_loop(0, min(w.e, w.c.agents), allocate, (cost, j.zeros_like(cost, dtype=bool)))[1]


def observe(w, s, options):
    """Radio beacons share current positions and ages. No next frame or future calls."""
    c, m = w.c, w.map
    end, mask, cost = options
    r = w.radius[:, None, None]
    dist = distance(end[:, :, None] - m.xy[s.t])
    within = (dist <= r).astype(j.float32)
    near = 1 / (1 + (dist / (1.8 * r)) ** 4)
    age = m.weights * j.minimum(s.age, 60.0)
    peer = distance(end[:, :, None] - s.pos)
    same = w.air[:, None] == w.air[None]
    other = j.where(same[:, None], 1e5, peer).min(-1)
    closest = j.where((same & ~j.eye(c.agents, dtype=bool))[:, None], 1e5, peer).min(-1)
    cap = max(c.relay, 1.0)
    linked = ((other <= cap) | ~w.air[:, None]) if w.mixed else j.ones_like(mask)
    zero = j.zeros_like(cost)
    if w.e:
        active = w.pending(s)
        ed = distance(end[:, :, None] - s.events)
        # Prefer calls locally reachable sooner than by other vehicles.
        own = dispatch(w, s)
        priority = active * (1 + j.minimum(s.wait / 15, 2))
        rescue = ((ed <= r) * priority).sum(-1)
        progress = (ed[:, :1] - ed) / (DT * w.speed[:, None, None])
        if w.road_steps is not None:
            # Credit taking the next graph edge even if it initially points away
            # from the call. Fall back to physical distance near the goal.
            target_node = distance(m.nodes[:, None] - s.events).argmin(0)
            hops = w.road_steps[m.neighbors[s.node, :, None], target_node]
            routed = j.where(
                j.isfinite(hops) & (hops[:, :1] > 1), hops[:, :1] - hops, progress[c.drones :]
            )
            progress = j.concatenate((progress[: c.drones], routed))
        approach = (progress * own[:, None]).sum(-1)
        urgency = (priority * own[:, None] / (1 + (ed / 500) ** 2)).sum(-1)
    else:
        rescue = approach = urgency = zero
    stationary = (j.arange(9) == 0)[None, :]
    station = w.station_distance(end) if c.charging else zero
    features = (
        j.log1p((within * age).sum(-1) / 10),
        j.log1p((near * age).sum(-1) / 50),
        j.log1p(within.sum(-1)) * 0.5,
        j.log1p((within * (s.age >= c.threshold)).sum(-1)),
        linked,
        j.minimum(other / cap, 3.0),
        j.minimum(closest / 400, 2.0),
        rescue,
        approach,
        urgency,
        w.air[:, None],
        stationary,
        cost / 3000,
        s.energy[:, None] / c.battery,
        j.minimum(station / 500, 2.0),
        (station <= 100) & stationary & c.charging,
        j.sum((end - s.pos[:, None]) * s.velocity[:, None], -1) / (DT * w.speed[:, None] ** 2),
        j.minimum(end, m.extent - end).min(-1) / 1000,
    )
    return j.stack(j.broadcast_arrays(*features), -1).astype(j.float32)


def logits(params, features, mask):
    return j.where(mask, 3.0 * apply(params, features), -1e8)


def value_inputs(w, s, features, mask, central):
    local = j.concatenate((features[:, 0], j.where(mask[..., None], features, -j.inf).max(1)), -1)
    if not central:
        return local
    agents = j.concatenate((s.pos / w.map.extent, s.energy[:, None] / w.c.battery), -1)
    team = j.concatenate(
        (
            agents.ravel(),
            j.array(
                [
                    s.age.mean() / 30.0,
                    s.age.max() / 60.0,
                    w.pending(s).sum() / w.c.agents,
                    s.t / w.c.horizon,
                ]
            ),
        )
    )
    context = j.concatenate((local.mean(0), team))
    return j.concatenate((local, j.broadcast_to(context, (w.c.agents, context.size))), -1)


def decide(name, params, features, mask, noise):
    if name == "random":
        return j.argmax(j.where(mask, noise, -j.inf), -1)
    if name == "hold":
        return j.zeros(len(mask), j.int32)
    if name == "greedy":
        # Myopic weighted service volume, with 5x value per emergency.
        gain = (j.expm1(features[..., 0]) * 10 + 5 * features[..., 7]) * features[..., 4]
        scores = gain + 0.001 * features[..., 1]
    else:
        scores = logits(params, features, mask)
    return j.argmax(j.where(mask, scores, -j.inf), -1)
