"""Sparse rewards, finite power and eight-direction motions from DRL-CEWS."""
from pathlib import Path
from typing import NamedTuple

import jax.numpy as j
import numpy as np

OBSTACLES = (
    (0, 4, 1, 1), (0, 9, 1, 1), (0, 10, 2, 1), (2, 2, 2, 1), (4, 6, 3, 1),
    (4, 5, 1, 3), (5, 13, 1, 1), (6, 12, 2, 1), (6, 7, 1, 1), (6, 5, 1, 1),
    (10, 5, 3, 1), (11, 5, 1, 3), (10, 13, 1, 2), (10, 7, 1, 1), (11, 13, 2, 1),
    (12, 0, 1, 2), (12, 5, 1, 1), (12, 7, 1, 1), (15, 11, 1, 1),
)
WALL = np.zeros((16, 16), bool)
for x, y, w, h in OBSTACLES:
    WALL[x:x+w, y:y+h] = True

BASE = np.array([[4., 12.], [12., 10.]], np.float32)
CAPACITY, RADIUS, EPS = 40., 1.1, 1e-4
HORIZON = 500
POI = np.loadtxt(Path(__file__).with_name("poi.csv"), delimiter=",", skiprows=1).astype(np.float16)


def scene(seed=1, randomize=False, sites=100):
    if randomize:
        rng = np.random.default_rng(seed)
        cells = np.argwhere(~WALL)
        result = rng.uniform(.001, .999, (sites, 3))
        result[:, :2] += cells[rng.integers(len(cells), size=len(result))]
        return with_targets(result)
    # Match the original point-by-point rejection sampling after float16 rounding.
    rng = np.random.RandomState(seed)
    points = POI[:sites].copy()
    for p in points:
        while (p[:2] >= 1).any() or WALL[tuple((p[:2] * 16).astype(int))]:
            p[:] = rng.rand(3)
    points[:, :2] *= 16
    return with_targets(points)


# Actions in the upstream order. The length of a diagonal is 0.8 * sqrt(2).
DIRECTIONS = np.array([[0, 1], [0, -1], [1, 0], [1, 1], [1, -1], [-1, 0], [-1, 1], [-1, -1]], np.int32)
COORD = np.indices((21, 21)).reshape(2, -1).T
GRID = COORD.astype(np.float32) * .8
FREE = np.ones(441, bool)
for x, y, w, h in OBSTACLES:
    FREE &= ~((GRID[:, 0] > x) & (GRID[:, 0] < x+w) & (GRID[:, 1] > y) & (GRID[:, 1] < y+h))


def with_targets(points):
    squared = ((points[:, None, :2] - GRID) ** 2).sum(-1)
    nearest = np.where(FREE, squared, np.inf).argmin(1)
    return np.column_stack((points, nearest)).astype(np.float32)


class State(NamedTuple):
    t: j.ndarray
    pos: j.ndarray
    energy: j.ndarray
    remaining: j.ndarray
    visits: j.ndarray
    charge_mode: j.ndarray
    stock: j.ndarray
    charged: j.ndarray
    refills: j.ndarray
    distance: j.ndarray
    collisions: j.ndarray
    collected: j.ndarray
    milestone: j.ndarray
    reward: j.ndarray


def reset(agents=2, sites=100, stock=40.):
    zero = j.zeros(agents)
    return State(j.array(0), j.full((agents, 2), 8.), j.full(agents, CAPACITY), j.full(sites, 5.),
                 j.zeros(sites), j.zeros(agents, bool), j.full(2, float(stock)), zero, zero, zero, zero,
                 zero, j.array(1), j.array(0.))


def decode(index, agents=2):
    return ((index[..., None] >> j.arange(agents)) & 1).astype(bool)


def encode(pos):
    # Quantise at exact lattice boundaries, suppressing float32 roundoff.
    cells = j.clip(j.ceil(pos / .8 - 1e-5).astype(j.int32), 0, 20)
    return cells @ j.array([21, 1])


def legal(pos):
    lo = j.asarray(OBSTACLES)[:, :2]
    hi = lo + j.asarray(OBSTACLES)[:, 2:]
    p = pos[..., None, :]
    # The obstacle rectangles have open boundaries in this environment.
    return ((pos >= 0) & (pos <= 16)).all(-1) & ~((p > lo) & (p < hi)).all(-1).any(-1)


def fairness(visits):
    norm = visits @ visits
    return j.where(norm >= 100., visits.sum() ** 2 / (len(visits) * j.maximum(1., norm)), 0.)


def step(s, points, category, heading):
    agents = len(s.pos)
    mode = decode(category, agents)
    delta = j.asarray(DIRECTIONS)[heading] * .8
    scale = j.minimum(1., s.energy / (.1 * j.linalg.norm(delta, axis=-1))) * (s.energy >= EPS)
    distance = j.linalg.norm(delta, axis=-1) * scale
    end = s.pos + delta * scale[:, None]
    end = j.where((scale == 1)[:, None], .8 * j.rint(end / .8), end)
    valid = legal(end)
    pos = j.where(valid[:, None], end, s.pos)
    after = j.maximum(0., s.energy - .1 * distance)
    live = after >= EPS
    station_distance = j.linalg.norm(pos[:, None] - BASE, axis=-1)
    match = station_distance.argmin(1)
    at_station = mode & live & (station_distance.min(1) <= RADIUS)
    demand = j.minimum(10., CAPACITY - after) * at_station
    contacts = j.linalg.norm(pos[:, None] - points[None, :, :2], axis=-1) <= RADIUS
    remaining, visits, stock = s.remaining, s.visits, s.stock
    gains, fills = [], []
    for i in range(agents):
        fill = j.minimum(stock[match[i]], demand[i])
        stock = stock.at[match[i]].add(-fill)
        reach = contacts[i] & ~mode[i] & live[i]
        amount = j.minimum(1., remaining) * reach
        cost = amount * points[:, 2] / 5
        cost = j.where(cost > EPS, cost, 0.)
        budget = after[i] - j.concatenate((j.zeros(1), j.cumsum(cost)[:-1]))
        paid = j.minimum(cost, budget) * (budget >= EPS)
        fraction = j.where(budget >= cost, 1., paid / j.maximum(EPS, cost))
        remaining = j.maximum(0., remaining - amount * fraction * (paid > 0))
        visits += paid > 0
        gains.append(j.minimum(after[i], paid.sum()))
        fills.append(fill)
    gain, fill = j.stack(gains), j.stack(fills)
    collected = s.collected + gain
    battery = after - gain + fill
    ratio = collected.sum() / points[:, 2].sum()
    # One milestone per tick. Use integer counts to avoid drifting past 100%.
    hit = (ratio + 1e-6 >= s.milestone * .05) & (s.milestone <= 20)
    external = hit * j.where(ratio >= .6, 5., 1.)
    penalty = (~valid).astype(j.float32) + (battery < 20.)
    worker = (fill > .2 * CAPACITY) * valid - .1 * penalty
    reward = external + (worker * live).mean() * 2.
    nxt = State(s.t + 1, pos, battery, remaining, visits, mode, stock, s.charged + fill,
                s.refills + (fill > 0), s.distance + distance, s.collisions + ~valid, collected,
                s.milestone + hit, s.reward + reward)
    return nxt, reward


def metrics(s, points):
    used = .1 * s.distance + s.collected
    supply = CAPACITY + s.charged
    equity = fairness(s.visits)
    return {
        "collection": s.collected.sum() / points[:, 2].sum(),
        "coverage": (1 - s.remaining / 5).mean(), "fairness": equity,
        "efficiency": equity * (s.collected / j.maximum(used, 1e-8)).mean(),
        "energy": used.sum(), "consumption_ratio": (used / supply).mean(),
        "charged": s.charged.sum(), "refills": s.refills.sum(),
        "distance": s.distance.sum(), "collisions": s.collisions.sum(),
        "alive": (s.energy >= EPS).mean(), "reward": s.reward,
    }
