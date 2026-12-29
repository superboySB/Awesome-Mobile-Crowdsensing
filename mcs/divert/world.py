"""Finite shared chargers and energy-limited payloads from e-Divert data_collection4."""
from pathlib import Path
from typing import NamedTuple

import jax.numpy as j
import numpy as np

from mcs.ec3.world import RADIUS, jain

OBSTACLES = (
    (0, 3, 1, 1), (2, 9, 2, 1), (1, 3, 1, 2), (2, 15, 2, 1), (2, 0, 1, 1),
    (4, 4, 1, 1), (5, 4, 1, 3), (5, 11, 1, 3), (10, 0, 3, 1), (10, 1, 1, 1),
    (10, 5, 1, 3), (8, 10, 3, 1), (9, 15, 1, 1), (13, 6, 1, 2), (13, 13, 1, 2),
    (12, 15, 4, 1), (15, 10, 1, 1),
)
WALL = np.zeros((16, 16), bool)
for x, y, w, h in OBSTACLES:
    WALL[x:x+w, y:y+h] = True

STATIONS = np.array([[3, 13], [10, 13], [8, 8], [6, 2], [14, 4]], np.float32)
BATTERY = 50.
POI = np.loadtxt(Path(__file__).with_name("poi.csv"), delimiter=",", skiprows=1).astype(np.float16)
POI[:, :2] *= 16


def access_points(xy):
    """A stationary vehicle inside a charger cannot collect, even at an empty station.

    For each such point, find a nearby free location that can serve it without
    entering a charger disk. Use only the fixed public map and the current PoIs.
    """
    offsets = xy[:, None] - STATIONS
    distances = np.linalg.norm(offsets, axis=-1)
    i = np.flatnonzero(distances.min(1) <= RADIUS + .02)
    result = xy.copy()
    origin = STATIONS[distances[i].argmin(1)]
    angles = np.linspace(0, 2*np.pi, 64, endpoint=False)
    ring = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    candidates = origin[:, None] + (RADIUS + .001) * ring
    valid = ~WALL[tuple(np.moveaxis(candidates.astype(int), -1, 0))]
    gap = np.linalg.norm(candidates - xy[i, None], axis=-1)
    pick = np.where(valid, gap, np.inf).argmin(1)
    result[i] = candidates[np.arange(len(i)), pick]
    return np.clip(result, .001, 15.999)


def scene(seed=0, randomize=0.):
    points = POI.astype(np.float32)
    if randomize:
        rng = np.random.default_rng(seed)
        cells = np.argwhere(~WALL)
        idx = rng.integers(0, len(cells), len(points))
        points[:, :2] = cells[idx] + rng.uniform(.001, .999, (len(points), 2))
        points[:, 2] = rng.uniform(.001, 1., len(points))
    return np.column_stack((points, access_points(points[:, :2])))


class State(NamedTuple):
    t: j.ndarray
    pos: j.ndarray
    energy: j.ndarray
    stock: j.ndarray
    remaining: j.ndarray
    visits: j.ndarray
    distance: j.ndarray
    collisions: j.ndarray
    refills: j.ndarray
    charged: j.ndarray
    rewards: j.ndarray


def reset():
    return State(j.array(0), j.full((2, 2), 8.), j.full(2, BATTERY), j.full(5, BATTERY),
                 j.full(len(POI), 5.), j.zeros(len(POI)), j.zeros(2), j.zeros(2),
                 j.zeros(2), j.zeros(2), j.zeros(2))


def legal(pos):
    x, y = j.moveaxis(j.floor(pos).astype(j.int32), -1, 0)
    return ((pos >= 0) & (pos < 16)).all(-1) & ~j.asarray(WALL)[x, y]


def clear(pos, delta):
    fraction = j.array([.25, 1/3, .5, 2/3, .75, 1.])
    return legal(pos[:, None] + delta[:, None] * fraction[None, :, None]).all(1)


def step(s, points, action):
    """Move simultaneously, then allocate shared stock and data in agent order."""
    budget = j.minimum(1., s.energy / .1)
    scale = j.minimum(1., budget / j.maximum(j.linalg.norm(action, axis=-1), 1e-8))
    delta = action * scale[:, None]
    moved = j.linalg.norm(delta, axis=-1)
    valid = clear(s.pos, delta)
    pos = s.pos + delta * valid[:, None]
    after_move = j.maximum(0., s.energy - .1 * moved)
    near = j.linalg.norm(pos[:, None] - STATIONS, axis=-1) <= RADIUS
    at_station = near.any(1)
    picked = near.argmax(1)
    requested = j.minimum(10., BATTERY - after_move) * at_station
    stock, remaining = s.stock, s.remaining
    in_range = j.linalg.norm(pos[:, None] - points[None, :, :2], axis=-1) <= RADIUS
    contact = in_range & ~at_station[:, None] & (after_move[:, None] > 0)
    visits = s.visits + j.cumsum(contact.astype(j.float32), axis=0)
    gains, fills = [], []
    for i in range(2):
        station = picked[i]
        fill = j.minimum(stock[station], requested[i])
        stock = stock.at[station].add(-fill)
        demand = contact[i] * j.minimum(remaining, 1.)
        amount = demand @ points[:, 2] / 5
        # Debit only the fraction paid for. This prevents data from disappearing
        # when the last battery unit is smaller than the total in-range payload.
        paid = j.minimum(after_move[i], amount)
        # Exact unity matters on GPU. Approximate amount / amount can leave
        # a residual of 1e-15 and keep the controller servicing a drained site.
        ratio = j.where(amount <= after_move[i], 1., paid / j.maximum(amount, 1e-9))
        remaining = j.maximum(0., remaining - ratio * demand)
        gains.append(paid)
        fills.append(fill)
    value, charge = j.stack(gains), j.stack(fills)
    energy = after_move + charge - value
    score = value / (.1 * moved + value + 1e-4) + charge / BATTERY / (.1 * moved + 1e-4)
    penalty = (~valid).astype(j.float32) + (after_move < 10) * moved
    reward = j.clip(j.where(value + charge > 0, 10 * score * jain(visits), -moved) - penalty, -2., 2.)
    return State(s.t + 1, pos, energy, stock, remaining, visits[-1], s.distance + moved,
                 s.collisions + ~valid, s.refills + (charge > 0), s.charged + charge,
                 s.rewards + reward), reward


def metrics(s, points):
    collected = (1 - s.remaining / 5) * points[:, 2]
    ratio = collected.sum() / points[:, 2].sum()
    used = .1 * s.distance.sum() + collected.sum()
    return {
        "collection": ratio, "covered": (s.visits > 0).mean(), "fairness": jain(collected),
        "efficiency": ratio * jain(collected) * BATTERY / j.maximum(used, 1e-8),
        "energy": used, "charged": s.charged.sum(), "refills": s.refills.sum(),
        "distance": s.distance.sum(), "collisions": s.collisions.sum(),
        "alive": (s.energy > .005).mean(), "reward": s.rewards.sum(),
    }
