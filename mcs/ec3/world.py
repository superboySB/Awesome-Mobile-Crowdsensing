"""Two continuous-action UAVs on the 16 x 16 map from DRL-EC3's env0.

Static data from BIT-MCS/DRL-EC3, see LICENSE in this directory. Neither
distances nor energy in env0 are in the physical units of the city simulator.
"""
from pathlib import Path
from typing import NamedTuple

import jax.numpy as j
import numpy as np
from scipy.sparse.csgraph import shortest_path

OBSTACLES = (
    (0, 4, 1, 1), (0, 9, 1, 1), (0, 10, 2, 1), (2, 2, 2, 1), (3, 6, 4, 1),
    (4, 4, 1, 4), (5, 13, 1, 1), (6, 12, 2, 1), (10, 5, 3, 1), (11, 5, 1, 3),
    (10, 13, 1, 2), (11, 13, 2, 1), (12, 0, 1, 2), (12, 5, 1, 1), (12, 7, 1, 1),
    (15, 11, 1, 1),
)
WALL = np.zeros((16, 16), bool)
for x, y, w, h in OBSTACLES:
    WALL[x:x+w, y:y+h] = True

POI = np.loadtxt(Path(__file__).with_name("poi.csv"), delimiter=",", skiprows=1).astype(np.float16)
RELOCATE = np.flatnonzero(WALL[tuple((POI[:, :2] * 16).astype(int).T)])
RADIUS = 1.1
HORIZON = 500
BATTERY = 500.


def scene(seed: int = 0, randomize: float = 0.) -> np.ndarray:
    """By default only points inside obstacles are rerolled. See stress protocol."""
    points = POI.copy()
    rng = np.random.RandomState(seed)
    replace = np.flatnonzero(rng.rand(len(POI)) < randomize) if randomize else []
    for index in np.union1d(RELOCATE, replace).astype(int):
        while True:
            candidate = rng.rand(3).astype(np.float16)
            x, y = (candidate[:2] * 16).astype(int)
            if x < 16 and y < 16 and not WALL[x, y] and candidate[2] > 0:
                points[index] = candidate
                break
    points[:, :2] *= 16
    return points.astype(np.float32)


class State(NamedTuple):
    t: j.ndarray
    pos: j.ndarray
    energy: j.ndarray
    remaining: j.ndarray  # packets of 1/5 the original amount
    visits: j.ndarray
    distance: j.ndarray
    collisions: j.ndarray
    connected: j.ndarray
    rewards: j.ndarray


def reset():
    return State(j.array(0), j.full((2, 2), 8.), j.full(2, BATTERY), j.full(len(POI), 5.),
                 j.zeros(len(POI)), j.zeros(2), j.zeros(2), j.array(0.), j.zeros(2))


def jain(x):
    return j.sum(x, axis=-1)**2 / j.maximum(x.shape[-1] * j.sum(x**2, axis=-1), 1e-10)


def legal(xy):
    cells = j.floor(xy).astype(j.int32)
    return ((xy >= 0) & (xy < 16)).all(-1) & ~j.asarray(WALL)[cells[..., 0], cells[..., 1]]


def step(s, points, action, link_range=8.):
    """Both agents move, then collect in agent order, as in env0.step.

    The largest possible data load (256) plus 500 full movements (50)
    cannot exhaust the original battery, so no early terminal is reachable.
    """
    delta = action / j.maximum(j.linalg.norm(action, axis=-1, keepdims=True), 1.)
    moved = j.linalg.norm(delta, axis=-1)
    valid = legal(s.pos + delta)
    pos = s.pos + delta * valid[:, None]
    contact = j.sum((pos[:, None] - points[None, :, :2])**2, -1) <= RADIUS**2
    through = j.cumsum(contact.astype(j.float32), axis=0)
    visits = s.visits + through
    taken = j.minimum(s.remaining, through)
    totals = taken @ (points[:, 2] / 5.)
    value = j.stack((totals[0], totals[1] - totals[0]))
    energy = .1 * moved + value
    positive = 10 * value * jain(visits) / (energy + 1e-4)
    reward = j.clip(j.where(value > 0, positive, -moved) - (~valid), -2., 1.)
    connected = j.linalg.norm(pos[0] - pos[1]) <= link_range
    return State(s.t + 1, pos, s.energy - energy, s.remaining - taken[-1],
                 visits[-1], s.distance + moved, s.collisions + ~valid,
                 s.connected + connected, s.rewards + reward), reward


def metrics(s, points):
    fraction = 1 - s.remaining / 5
    collected = points[:, 2] * fraction
    ratio = collected.sum() / points[:, 2].sum()
    # Accumulate analytically to avoid subtracting two nearly equal float32 energies.
    energy = .1 * s.distance.sum() + collected.sum()
    efficiency = ratio * jain(collected) * BATTERY / j.maximum(energy, 1e-8)
    return {
        "collection": ratio, "covered": (s.visits > 0).mean(), "fairness": jain(collected),
        "normalized_fairness": jain(fraction), "visit_fairness": jain(s.visits),
        "efficiency": efficiency, "energy": energy, "collisions": s.collisions.sum(),
        "distance": s.distance.sum(), "link": s.connected / j.maximum(s.t, 1),
        "reward": s.rewards.sum(),
    }


def raster(s, points):
    """80 x 80 x 3 map diagnostic with env0 coordinates, residual data, UAV and visits."""
    xy = np.asarray(points)
    image = np.zeros((2, 80, 80, 3), np.float32)
    image[:, :4, :, 0] = image[:, -4:, :, 0] = -1
    image[:, :, :4, 0] = image[:, :, -4:, 0] = -1
    remaining, visits = np.asarray(s.remaining), np.asarray(s.visits)
    for i, (x, y) in enumerate((xy[:, :2] * 4 + 8).astype(int)):
        image[:, x:x+2, y:y+2, 0] = xy[i, 2] * remaining[i] / 5
        image[:, x:x+2, y:y+2, 2] = .001 * visits[i]
    for x, y, w, h in OBSTACLES:
        image[:, 8+4*x:8+4*(x+w), 8+4*y:8+4*(y+h), 0] = -1
    for i, (x, y) in enumerate((np.asarray(s.pos) * 4 + 8).astype(int)):
        image[i, x:x+4, y:y+4, 1] = float(s.energy[i]) / BATTERY
    return image


def _paths(wall=WALL):
    """Shortest paths between accessible cell centres, with four-neighbour edges."""
    coords = np.indices((16, 16)).reshape(2, -1).T
    graph = np.abs(coords[:, None] - coords).sum(-1) == 1
    graph &= ~wall.ravel()[:, None] & ~wall.ravel()
    distance, predecessor = shortest_path(graph, directed=False, return_predecessors=True)
    # predecessor[goal, here] is the first hop in the reverse direction.
    nxt = coords[predecessor.T.clip(min=0)] + .5
    return distance.astype(np.float32), nxt.astype(np.float32)


PATH, NEXT = _paths()
