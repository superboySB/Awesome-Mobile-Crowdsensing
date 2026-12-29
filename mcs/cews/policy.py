"""Joint task distribution, independent navigation heads, and EMD curiosity."""
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np
from scipy.sparse.csgraph import shortest_path

from mcs.policy import network

from .world import (
    BASE,
    CAPACITY,
    COORD,
    DIRECTIONS,
    EPS,
    FREE,
    GRID,
    HORIZON,
    RADIUS,
    WALL,
    encode,
)


def _graph():
    shift = COORD[:, None] + DIRECTIONS
    free = ((shift >= 0) & (shift <= 20)).all(-1) & FREE[:, None]
    dest = np.clip(shift @ [21, 1], 0, 440)
    free &= FREE[dest]
    graph = np.zeros((441, 441))
    graph[np.arange(441)[:, None], dest] = free * np.linalg.norm(DIRECTIONS, axis=-1)
    dist = shortest_path(graph, directed=False)
    stations = np.linalg.norm(GRID[:, None] - BASE, axis=-1).argmin(0)
    return free, dest, np.where(np.isfinite(dist), dist, 99.).astype(np.float32), stations


VALID, NEXT, PATH, STATIONS = _graph()
VECTOR, OPTIONS = 13, 10


class Observation(NamedTuple):
    feature: j.ndarray
    candidate: j.ndarray
    raster: j.ndarray


def observe(s, points):
    """Candidate decision features use current map contents and static distances."""
    k = len(s.pos)
    site = points[:, 3].astype(j.int32)
    start = encode(s.pos)
    valid = j.asarray(VALID)[start]
    destination = j.asarray(NEXT)[start]
    after = j.asarray(GRID)[destination]
    path = j.asarray(PATH)
    distances = path[start]
    d = j.linalg.norm(s.pos[:, None] - points[None, :, :2], axis=-1)
    viable = j.minimum(1., s.remaining) * points[:, 2] / 5 > EPS
    west_east = (points[None, :, 0] >= 8) == j.arange(k)[:, None]
    tasks = viable & (west_east | (k == 1))
    active = tasks.any(-1)
    rank = distances[:, site] + .3 * d
    target = j.where(tasks, rank, j.inf).argmin(1)
    station = j.where(s.stock > .01, distances[:, STATIONS], j.inf).argmin(1)
    stock = s.stock[station]
    depot = j.asarray(BASE)[station]
    docked = j.linalg.norm(s.pos - depot, axis=-1) <= RADIUS
    row = j.arange(k)
    dest_task = path[destination, site[target, None]]
    dest_power = path[destination, j.asarray(STATIONS)[station, None]]
    dist_task = distances[row, site[target]]
    dist_power = distances[row, j.asarray(STATIONS)[station]]
    target_gap = j.linalg.norm(after - points[target, None, :2], axis=-1)
    depot_gap = j.linalg.norm(after - depot[:, None], axis=-1)
    reach = j.linalg.norm(after[:, :, None] - points[None, None, :, :2], axis=-1) <= RADIUS
    serviced = reach & tasks[:, None]
    amount = (serviced * (s.remaining * points[:, 2])).sum(-1) / 10
    diagonal = j.broadcast_to((j.asarray(DIRECTIONS) != 0).all(-1), valid.shape)
    feature = (
        s.energy / CAPACITY, s.energy < 20., s.energy < 38., s.charge_mode, stock > .01, stock / 40.,
        active, docked, s.pos[:, 0] / 16, s.pos[:, 1] / 16, dist_task / 20., dist_power / 20.,
        j.full(k, s.t / HORIZON),
    )
    candidate = (
        valid, diagonal, dist_task[:, None] - dest_task, dist_power[:, None] - dest_power,
        target_gap <= RADIUS, depot_gap <= RADIUS, j.minimum(target_gap / 3., 1.),
        j.minimum(depot_gap / 3., 1.), amount, serviced.sum(-1) / 4.,
    )
    return j.stack(feature, axis=-1).astype(j.float32), j.stack(candidate, axis=-1).astype(j.float32)


def raster(s, points):
    index = (points[:, :2] / 2).astype(j.int32) @ j.array([8, 1])
    volumes = j.bincount(index, weights=points[:, 2] * s.remaining / 5, length=64)
    visits = j.bincount(index, weights=s.visits / 5, length=64)
    walls = j.asarray(WALL).reshape(8, 2, 8, 2).mean((1, 3))
    xy = j.minimum((s.pos / 2).astype(j.int32), 7)
    craft = j.zeros((8, 8, 2)).at[xy[:, 0], xy[:, 1], j.arange(2)].set(s.energy / CAPACITY)
    power = j.zeros((8, 8)).at[j.array([2, 6]), j.array([6, 5])].set(s.stock / 40.)
    planes = j.stack((walls, volumes.reshape(8, 8), visits.reshape(8, 8), power), -1)
    return j.concatenate((planes, craft), -1)


def rule(feature, candidates):
    """Charge until almost full, otherwise collect and favour cardinal motions."""
    low = feature[..., 1] > 0
    charging = (feature[..., 2] * feature[..., 3] * feature[..., 7]) > 0
    mode = (low | charging) & (feature[..., 4] > 0)
    tasks = feature[..., 6] > 0
    c = candidates
    data = 2*c[..., 2] + 3*c[..., 4] - .5*c[..., 6] + .5*c[..., 8] + c[..., 9]
    power = 2*c[..., 3] + 3*c[..., 5] - .5*c[..., 7]
    score = j.where(mode[..., None], power, j.where(tasks[..., None], data, 0.)) - .45*c[..., 1]
    heading = j.where(c[..., 0] > 0, score, -j.inf).argmax(-1)
    category = mode.astype(j.int32) @ (1 << j.arange(feature.shape[-2]))
    return category, heading


def mlp(params, x):
    for w, b in params[:-1]:
        x = jax.nn.relu(x @ w + b)
    w, b = params[-1]
    return x @ w + b


def make_actor(seed):
    ka, kb, kc = jax.random.split(jax.random.key(seed), 3)
    return {
        "filter": jax.nn.initializers.glorot_uniform()(ka, (3, 3, 6, 8)),
        "head": network(kb, (4*4*8 + 2*VECTOR, 64, 64, 5 + 2*8)),
        "nav": network(kc, (VECTOR + OPTIONS + 8, 32, 32, 1), 1.),
    }


def predict(net, obs):
    batch = len(obs.feature)
    spatial = jax.lax.conv_general_dilated(obs.raster, net["filter"], (2, 2), "SAME",
                                           dimension_numbers=("NHWC", "HWIO", "NHWC"))
    x = j.concatenate((jax.nn.relu(spatial).reshape((batch, -1)), obs.feature.reshape((batch, -1))), -1)
    out = mlp(net["head"], x)
    context = j.concatenate((obs.feature, out[:, 5:].reshape((batch, 2, 8))), -1)
    expanded = j.broadcast_to(context[:, :, None], (batch, 2, 8, context.shape[-1]))
    nav = mlp(net["nav"], j.concatenate((expanded, obs.candidate), -1))[..., 0]
    return out[:, :4], j.where(obs.candidate[..., 0] > 0, nav, -1e8), out[:, 4]


def make_emd(seed):
    ka, kb = jax.random.split(jax.random.key(seed + 1000))
    return {"embedding": jax.random.normal(ka, (441, 8)), "forward": network(kb, (16, 128, 128, 8))}


def curiosity(net, start, end, heading):
    """EMD trains both embeddings. Only navigation enters the forward model."""
    x = j.concatenate((net["embedding"][start], jax.nn.one_hot(heading, 8)), -1)
    diff = mlp(net["forward"], x) - net["embedding"][end]
    return .5 * (diff ** 2).sum(-1).mean(-1)
