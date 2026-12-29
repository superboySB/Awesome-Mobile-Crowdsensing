"""Two airborne collectors, a shared charging station and explicit task modes."""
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

BASE = np.array([4., 12.], np.float32)
CAPACITY, RADIUS, EPS = 40., 1.1, 1e-4
HORIZON = 500
POI = np.loadtxt(Path(__file__).with_name("poi.csv"), delimiter=",", skiprows=1).astype(np.float16)


def scene(seed=1, randomize=False):
    if randomize:
        rng = np.random.default_rng(seed)
        cells = np.argwhere(~WALL)
        result = rng.uniform(.001, .999, (len(POI), 3))
        result[:, :2] += cells[rng.integers(len(cells), size=len(result))]
        return result.astype(np.float32)
    # Match the original point-by-point rejection sampling after float16 rounding.
    rng = np.random.RandomState(seed)
    points = POI.copy()
    for p in points:
        while (p[:2] >= 1).any() or WALL[tuple((p[:2] * 16).astype(int))]:
            p[:] = rng.rand(3)
    points[:, :2] *= 16
    return points.astype(np.float32)


class State(NamedTuple):
    t: j.ndarray
    pos: j.ndarray
    energy: j.ndarray
    remaining: j.ndarray
    visits: j.ndarray
    charge_mode: j.ndarray
    charged: j.ndarray
    refills: j.ndarray
    distance: j.ndarray
    collisions: j.ndarray
    reward: j.ndarray


def reset():
    return State(j.array(0), j.full((2, 2), 8.), j.full(2, CAPACITY), j.full(len(POI), 5.),
                 j.zeros(len(POI)), j.zeros(2, bool), j.zeros(2), j.zeros(2), j.zeros(2),
                 j.zeros(2), j.array(0.))


def legal(pos):
    x, y = j.moveaxis(j.floor(pos).astype(j.int32), -1, 0)
    return ((pos >= 0) & (pos < 15.9)).all(-1) & ~j.asarray(WALL)[x, y]


def decode(index):
    """True means charging. Bit zero controls the first UAV."""
    return ((index[..., None] >> j.arange(2)) & 1).astype(bool)


def fairness(visits):
    denominator = visits @ visits
    # Each visit counts as .001 in the reference simulator.
    return j.where(denominator >= 100, visits.sum() ** 2 / (len(visits) * j.maximum(1., denominator)), 0.)


def step(s, points, mode, delta):
    """Apply one joint decision. Calls to a depleted battery are ignored."""
    n = j.linalg.norm(delta, axis=-1)
    power = j.minimum(1., s.energy / j.maximum(.1 * n, 1e-9))
    travel = delta * ((s.energy >= EPS) * power / j.maximum(1., n))[:, None]
    distance = j.linalg.norm(travel, axis=-1)
    valid = legal(s.pos + travel)
    pos = s.pos + travel * valid[:, None]
    after_move = j.maximum(s.energy - .1 * distance, 0.)
    active = after_move >= EPS
    charge = mode & active & (j.linalg.norm(pos - BASE, axis=-1) <= RADIUS)
    fill = j.minimum(10., CAPACITY - after_move) * charge
    contacts = j.linalg.norm(pos[:, None] - points[None, :, :2], axis=-1) <= RADIUS
    remaining, visits = s.remaining, s.visits
    gains = []
    for i in range(2):
        reach = contacts[i] & ~mode[i] & active[i]
        amount = j.minimum(1., remaining) * reach
        cost = amount * points[:, 2] / 5
        cost = j.where(cost > EPS, cost, 0.)
        # Serve in source point order until energy runs out.
        budget = after_move[i] - j.concatenate((j.zeros(1), j.cumsum(cost)[:-1]))
        live = budget >= EPS
        paid = j.minimum(budget, cost) * live
        fraction = j.where(budget >= cost, 1., paid / j.maximum(EPS, cost))
        remaining = j.maximum(remaining - amount * fraction * (cost > 0) * live, 0.)
        visits = visits + (live & reach)
        gains.append(j.minimum(after_move[i], paid.sum()))
    gain = j.stack(gains)
    battery = after_move + fill - gain
    work = gain / (gain + .1 * distance + EPS)
    station = (1.2 * fill / CAPACITY) / (.1 * distance + EPS)
    penalty = (~valid).astype(j.float32) + (battery < 20.)
    reward = battery.mean() / CAPACITY * fairness(visits) * (work + station).sum() * 10
    reward -= (penalty * active).sum()
    nxt = State(s.t + 1, pos, battery, remaining, visits, mode, s.charged + fill,
                s.refills + (fill > 0), s.distance + distance, s.collisions + ~valid, s.reward + reward)
    return nxt, reward


def metrics(s, points):
    collected = ((1 - s.remaining / 5) * points[:, 2]).sum()
    used = .1 * s.distance.sum() + collected
    supplied = 2 * CAPACITY + s.charged.sum()
    ratio = collected / points[:, 2].sum()
    equity = fairness(s.visits)
    return {
        "collection": ratio, "covered": (s.visits > 0).mean(), "fairness": equity,
        "efficiency": ratio * equity * supplied / j.maximum(used, 1e-8),
        "energy": used, "charged": s.charged.sum(), "refills": s.refills.sum(),
        "distance": s.distance.sum(), "collisions": s.collisions.sum(),
        "alive": (s.energy >= EPS).mean(), "reward": s.reward,
    }
