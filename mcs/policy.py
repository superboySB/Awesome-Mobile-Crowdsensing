"""Shared candidate scorer and privileged team value features."""

import jax
import jax.numpy as j

from .world import DT, distance, pd_motion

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


def control_mask(w, s, options):
    """Use only real motion primitives to return low-energy UAVs to a pad.

    Evaluate two PD commands because the first step may overshoot a 100 m
    charging disc. The second action is lookahead only and is replanned after
    observing the next state. The hard environment mask remains authoritative.
    Cars reserve enough energy to stay on as relays, even on isolated roads.
    """
    end, valid, cost = options
    if not w.c.reserve:
        return valid
    d = w.c.drones
    remaining = w.c.horizon - s.t
    first = end[:d]
    dist = w.station_distance(first)
    delta = first - s.pos[:d, None]
    second = first[:, :, None] + pd_motion(w.steps[:d, None], delta[:, :, None] / DT)
    inside = ((second >= 0) & (second <= w.map.extent)).all(-1)
    closest = j.where(inside, w.station_distance(second), j.inf).min(-1)
    # Prefer reaching a pad in one step, then two, then making progress.
    eta = j.where(dist <= 100, 0.0, j.where(closest <= 100, 1.0, 2.0 + closest / 200))
    rank = j.where(valid[:d], eta + 0.0001 * dist, j.inf)
    docked = dist[:, 0] <= 100
    choice = j.where(docked, 0, rank.argmin(1))
    trigger = (dist[:, 0] / 180 + 6) * 2700
    refill = j.minimum(w.c.battery * 0.8, remaining * 2700)
    low = s.energy[:d] < j.minimum(remaining * 2700, j.where(docked, refill, trigger))
    air = j.where(low[:, None], j.arange(9) == choice[:, None], valid[:d])
    # Restrict expensive ground motion only if idling would exhaust the pack.
    keep = (s.energy[d:, None] - cost[d:]) >= (remaining - 1) * DT * 17.49
    car = valid[d:] & keep.at[:, 0].set(True)
    return j.concatenate((air, car))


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

    return match(cost)


def match(cost):
    """Greedy bipartite matching. Infinite costs mark unavailable pairs."""

    def allocate(_, carry):
        cost, chosen = carry
        pick = j.argmin(cost)
        row, col = pick // cost.shape[1], pick % cost.shape[1]
        chosen = chosen.at[row, col].set(chosen[row, col] | j.isfinite(cost[row, col]))
        return cost.at[row].set(j.inf).at[:, col].set(j.inf), chosen

    return jax.lax.fori_loop(0, min(cost.shape), allocate, (cost, j.zeros_like(cost, dtype=bool)))[1]


def relay_dispatch(w, s):
    """Assign an air responder and a vehicle in a reachable road component.

    A ground vehicle may support several UAVs without moving. For distant
    calls, reserve one reachable car and route it toward the closest point
    in its *own* component. Calls are scored only once released.
    """
    d, c = w.c.drones, w.c
    pending = w.pending(s) > 0
    free = s.energy > 0
    dist = distance(s.pos[:, None] - s.events)
    node_dist = distance(w.map.nodes[:, None] - s.events)
    reachable = j.isfinite(w.road_steps[s.node])
    local = j.where(reachable[:, :, None], node_dist[None], j.inf).argmin(1)
    closest = node_dist[local, j.arange(w.e)]
    possible = (closest <= c.relay + w.radius[0]) & free[d:, None] & pending
    hops = w.road_steps[s.node[:, None], local]
    # Approximate time to the overlapping relay and sensing discs. Use hop
    # count to break ties between nearby vehicles separated by a detour.
    travel = j.maximum(0.0, (dist[d:] - c.relay) / (DT * w.speed[d:, None]))
    support = j.where(possible, travel + 0.08 * hops, j.inf)
    eta = dist[:d] / (DT * w.speed[:d, None])
    air_cost = j.maximum(eta, support.min(0)) - 2 * s.wait
    air = match(j.where(free[:d, None], air_cost, j.inf))
    # Approach the chosen point also for ground collection. Reserve a relay
    # first where no car currently covers the incident.
    priority = (dist[d:].min(0) > c.relay) * 10 + air.any(0) * 2
    car = match(support + 0.1 * hops - priority - 2 * s.wait)
    return j.concatenate((air, car)), local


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
    # v1 accidentally retained the candidate's distance to its own starting
    # position and excluded same-role teammates. Old actors expect that input.
    diagonal = j.eye(c.agents, dtype=bool)
    exclude = diagonal if c.peers else same & ~diagonal
    closest = j.where(exclude[:, None], 1e5, peer).min(-1)
    cap = max(c.relay, 1.0)
    linked = ((other <= cap) | ~w.air[:, None]) if w.mixed else j.ones_like(mask)
    zero = j.zeros_like(cost)
    if w.e:
        active = w.pending(s)
        ed = distance(end[:, :, None] - s.events)
        # Prefer calls locally reachable sooner than by other vehicles.
        if c.dispatch == "relay":
            own, local = relay_dispatch(w, s)
        else:
            own = dispatch(w, s)
        priority = active * (1 + j.minimum(s.wait / 15, 2))
        rescue = ((ed <= r) * priority).sum(-1)
        progress = (ed[:, :1] - ed) / (DT * w.speed[:, None, None])
        if w.road_steps is not None:
            # Credit taking the next graph edge even if it initially points away
            # from the call. Fall back to physical distance near the goal.
            if c.dispatch == "relay":
                target_node = local[:, None]
            else:
                target_node = distance(m.nodes[:, None] - s.events).argmin(0)
            hops = w.road_steps[m.neighbors[s.node, :, None], target_node]
            routed = j.where(j.isfinite(hops) & (hops[:, :1] > 1), hops[:, :1] - hops, progress[c.drones :])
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
