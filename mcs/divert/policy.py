"""e-Divert's three-frame CNN-LSTM actor and charging-aware route planner."""
import jax
import jax.numpy as j

from mcs.ec3.policy import edge_policy as boundary
from mcs.ec3.policy import mlp
from mcs.ec3.world import HORIZON, _paths
from mcs.policy import network

from .world import BATTERY, RADIUS, STATIONS, WALL, clear, legal, metrics, reset, step

PATH, NEXT = _paths(WALL)
FRAME = 20 + 5 * 5 * 3
WIDTH = FRAME * 3


def image(s, points):
    centers = j.indices((5, 5)).reshape(2, -1).T - 2

    def patch(pos):
        cell = j.floor(points[:, :2] - pos + 2.5).astype(j.int32)
        inside = ((cell >= 0) & (cell < 5)).all(-1)
        idx = j.clip(5 * cell[:, 0] + cell[:, 1], 0, 24)
        data = j.bincount(idx, weights=inside * s.remaining * points[:, 2] / 5, length=25)
        visits = j.bincount(idx, weights=inside * s.visits / 5, length=25)
        coords = pos + centers
        near = j.linalg.norm(coords[:, None] - STATIONS, axis=-1) < RADIUS
        stock = near @ s.stock / BATTERY
        return j.stack((j.where(legal(coords), data, -1.), stock, j.log1p(visits)), -1).ravel()
    return jax.vmap(patch)(s.pos)


def make_actor(seed):
    def init(key):
        cnn, rnn, head = jax.random.split(key, 3)
        glorot = jax.nn.initializers.glorot_uniform()
        return {"filter": glorot(cnn, (3, 3, 3, 8)), "lstm": glorot(rnn, (20+32+16, 64)),
                "bias": j.zeros(64), "head": network(head, (36, 64, 64, 2))}
    return jax.vmap(init)(jax.random.split(jax.random.key(seed), 2))


def _forward(net, x):
    history = x.reshape((-1, 3, FRAME))[:, ::-1]
    images = history[..., 20:].reshape((-1, 5, 5, 3))
    conv = jax.lax.conv_general_dilated(images, net["filter"], (2, 2), "VALID",
                                        dimension_numbers=("NHWC", "HWIO", "NHWC"))
    embeddings = j.concatenate((history[..., :20], jax.nn.relu(conv).reshape((-1, 3, 32))), -1)
    h = c = j.zeros((len(history), 16))
    for frame in range(3):
        inputs = j.concatenate((embeddings[:, frame], h), -1)
        i, f, g, o = j.split(inputs @ net["lstm"] + net["bias"], 4, axis=-1)
        c = jax.nn.sigmoid(f + 1.) * c + jax.nn.sigmoid(i) * j.tanh(g)
        h = jax.nn.sigmoid(o) * j.tanh(c)
    action = mlp(net["head"], j.concatenate((history[:, -1, :20], h), axis=-1))
    return action.reshape((*x.shape[:-1], 2))


def actor(net, history):
    outputs = jax.vmap(_forward, (0, -2), out_axes=-2)(net, history)
    return j.tanh(outputs) * history[..., :1]


def observe(s, points, divert=True, demand=False):
    xy = points[:, :2]
    access = points[:, 3:]
    station = j.asarray(STATIONS)
    cell = j.array([16, 1])
    start = s.pos.astype(j.int32) @ cell
    dist = j.linalg.norm(xy - s.pos[:, None], axis=-1)
    charger_dist = j.linalg.norm(station - s.pos[:, None], axis=-1)
    parked = (charger_dist <= RADIUS).any(-1)
    served = (dist <= RADIUS) & ~parked[:, None]
    jobs = ((xy[:, 0] >= 8)[None] == j.arange(2)[:, None]) & (s.remaining > 0)
    active = jobs.any(-1) & (s.energy > 0)
    path = j.asarray(PATH)[start]
    hops = path[:, access.astype(j.int32) @ cell]
    if demand == 2:
        # A job inside the charging zone must be serviced from its rim.
        distance_to_access = j.linalg.norm(access[None] - s.pos[:, None], axis=-1)
        route = distance_to_access + .2 * hops
    else:
        route = hops + dist * .25
    idx = j.where(jobs, j.where(served, dist, 2 + route), j.inf).argmin(1)
    row = j.arange(2)
    station_cost = path[:, station.astype(j.int32) @ cell] + .25 * charger_dist
    stock = s.stock > .001
    if demand:
        # Reserve one sortie to the pad. Data are finite, so there is no
        # reason to fill to 40 if only a handful of sites remain.
        payload = (jobs * s.remaining * points[:, 2]).sum(1) / 5.
        expected = payload + .14 * jobs.sum(1)
        goal_energy = j.minimum(42., 5. + expected)
        shortfall = j.maximum(0., goal_energy[:, None] - s.energy[:, None] - s.stock)
        station_cost += .15 * shortfall
    refill = j.where(stock, station_cost, j.inf).argmin(1)
    refilling = (charger_dist[row, refill] <= RADIUS) & stock[refill]
    if demand:
        reserve = 5. + .2 * station_cost[row, refill]
        detour = (s.energy < goal_energy) & ((s.energy < reserve) | refilling) & stock.any() & divert
        if demand == 2:
            # An automatic top-up occurs on the station's very first
            # contact. Do not route back when a short final sortie suffices.
            detour &= refilling | (s.energy < expected + 2.)
    else:
        detour = ((s.energy < 14.) | (refilling & (s.energy < 40.))) & stock.any() & divert
    goal = j.where(detour[:, None], station[refill], access[idx])
    target = goal.astype(j.int32) @ cell
    d = j.linalg.norm(goal - s.pos, axis=-1)
    length = path[row, target]
    in_range = j.where(detour, refilling, served[row, idx])
    waypoint = j.asarray(NEXT)[start, target]
    delta = j.where((length <= 1)[:, None], goal, waypoint) - s.pos
    if demand == 2:
        direct = goal - s.pos
        first = direct / j.maximum(j.linalg.norm(direct, axis=-1, keepdims=True), 1.)
        visible = (d < 4.) & clear(s.pos, direct) & clear(s.pos, first)
        delta = j.where(visible[:, None], direct, delta)
    scale = j.linalg.norm(delta, axis=-1, keepdims=True)
    ahead = delta / j.maximum(scale, 1e-7)
    across = j.stack((-ahead[:, 1], ahead[:, 0]), axis=-1)
    axes = j.stack((ahead, across), axis=1) * j.minimum(1., scale[..., None])
    features = (
        active, in_range, j.minimum(d, 3.) / 3., j.minimum(3., length) / 3., j.minimum(1., scale[:, 0]),
        s.remaining[idx] / 5., points[idx, 2], detour, refilling, parked, jobs.mean(-1),
        (served & (s.remaining > 0)).sum(-1) / 5., s.stock[refill] / BATTERY,
        j.minimum(charger_dist[row, refill] / 10, 1.), s.energy / BATTERY,
        s.pos[:, 0] / 16., s.pos[:, 1] / 16., j.full(2, s.t / HORIZON),
        legal(s.pos + across), legal(s.pos - across),
    )
    return j.stack(features, axis=-1).astype(j.float32), axes


def edge_policy(obs):
    signal = boundary(obs)
    # Complete low-battery diversion and departure before returning to collection.
    direct = j.stack((1 - 2 * obs[..., 1], j.zeros_like(obs[..., 1])), -1)
    fixed = (obs[..., 7] > 0) | (obs[..., 9] > 0)
    return j.where(fixed[..., None], direct, signal) * obs[..., :1]


def movement(s, obs, axes, command):
    throttle = .5 * (command[:, 0] + 1.) * obs[:, 0]
    direct = throttle[:, None] * axes[:, 0]
    move = direct + .5 * throttle[:, None] * command[:, 1:2] * axes[:, 1]
    move = move / j.maximum(j.linalg.norm(move, axis=-1, keepdims=True), 1.)
    fallback = j.where(clear(s.pos, direct)[:, None], direct, 0.)
    return j.where(clear(s.pos, move)[:, None], move, fallback)


def settings(cfg):
    return {"memory": cfg.memory, "demand": cfg.demand}


def stack(history, frame, initial, memory):
    current = j.tile(frame, (1, 3))
    return j.where(initial | (memory == 0), current, j.concatenate((frame, history[:, :2*FRAME]), -1))


def episode(points, net, key, *, method="maddpg", memory=1, sigma=0., tape=False, train=False, demand=False):
    points = j.asarray(points)
    if method == "random":
        noise = jax.random.uniform(key, (HORIZON, 2, 2), minval=-1., maxval=1.)
    else:
        noise = jax.random.normal(key, (HORIZON, 2, 2)) * sigma

    def tick(carry, draw):
        s, history = carry
        if method == "random":
            move = draw
        else:
            obs, axes = observe(s, points, method != "no_divert", demand)
            if method in ("edge", "no_divert"):
                command = edge_policy(obs)
            elif method in ("maddpg", "guarded"):
                frame = j.concatenate((obs, image(s, points)), axis=-1)
                history = stack(history, frame, s.t == 0, memory)
                command = j.clip(actor(net, history) + draw, -1., 1.) * obs[:, :1]
            else:
                raise ValueError(method)
            move = movement(s, obs, axes, command)
            if method == "guarded":
                # A short action can end in a blocked cell even when the route
                # and its full-throttle endpoint passed the initial probes.
                # Never override a productive stop or a completed assignment.
                straight = axes[:, 0]
                safe = clear(s.pos, straight)
                idle = (j.linalg.norm(move, axis=-1) < 1e-4) & (obs[:, 1] == 0)
                move = j.where((safe & idle & (obs[:, 0] > 0))[:, None], straight, move)
        nxt, reward = step(s, points, move)
        if train:
            if demand:
                reward -= .25 * (nxt.distance - s.distance) + .025 * (nxt.charged - s.charged)
            return (nxt, history), (history, command, reward)
        return (nxt, history), nxt if tape else None

    initial = (reset(), j.zeros((2, WIDTH)))
    (end, _), trace = jax.lax.scan(tick, initial, noise)
    return metrics(end, points), trace


def validation_score(row, cfg):
    return row["efficiency"] + .15 * row["collection"] + .01 * row["alive"]
