"""A substitute disaster-response workload, not the unreleased DisasterSim."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from mcs.data import load_scene
from mcs.world import energy_cost

GRID = 12
LEVELS = 4
RISE = 45.0
DT = 15
HORIZON = 80
MOVES = np.array(
    [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], np.int32
)
ACTIONS = len(MOVES)


@dataclass(frozen=True)
class Config:
    drones: int = 3
    points: int = 96
    snr_db: float = 4.0
    battery: float = 185.0
    terrain_seed: int = 21


class State(NamedTuple):
    pos: jax.Array
    battery: jax.Array
    remaining: jax.Array
    offered: jax.Array
    shadow: jax.Array
    dropped: jax.Array
    collisions: jax.Array


class Options(NamedTuple):
    pos: jax.Array
    valid: jax.Array
    energy: jax.Array
    time: jax.Array
    distance: jax.Array
    snr: jax.Array


def terrain(seed, bases):
    rng = np.random.default_rng(seed)
    wall = rng.choice(4, (GRID, GRID), p=[0.7, 0.1, 0.12, 0.08])
    wall[bases[:, 0], bases[:, 1]] = 0
    return wall


def propagation(wall, spacing, points):
    """Cache voxel-to-source path loss, including sampled building occlusion."""
    cells = np.indices((GRID, GRID, LEVELS)).reshape(3, -1).T
    receiver = (cells + [0.5, 0.5, 1.0]) * spacing
    src = np.column_stack([points, np.full(len(points), 1.3)])
    ray = receiver[:, None] - src
    dist = np.maximum(np.linalg.norm(ray, axis=-1), 1.0)
    blocked = np.zeros_like(dist, bool)
    for alpha in (0.12, 0.32, 0.5, 0.7, 0.9):
        probe = src + alpha * ray
        ix = np.clip((probe[..., :2] / spacing[:2]).astype(int), 0, GRID - 1)
        blocked |= probe[..., 2] < wall[ix[..., 0], ix[..., 1]] * RISE
    loss = np.where(blocked, 113.63 + 11.6 * np.log10(dist) + 2.58, 84.64 + 15.5 * np.log10(dist) + 0.12)
    noise = -174 + 10 * np.log10(2.5e6) + 7
    return dist, 20 + 5 - loss - noise


class Scene:
    def __init__(self, c=Config()):
        base = load_scene("kaist", "static", 1)
        if not 1 <= c.points <= len(base.weights) or not 1 <= c.drones <= 5 or c.battery <= 0:
            raise ValueError("Use 1–187 targets, 1–5 aircraft and positive energy")
        self.c = c
        order = np.random.default_rng(734).permutation(len(base.weights))[: c.points]
        points = base.xy[0, order]
        self.points = j.asarray(points)
        spacing = np.r_[base.extent / GRID, RISE].astype(np.float32)
        self.spacing = j.asarray(spacing)
        bases = np.array([[5, 5, 0], [6, 6, 0], [5, 6, 0], [6, 5, 0], [4, 6, 0]], np.int32)[: c.drones]
        self.bases = j.asarray(bases)
        wall = terrain(c.terrain_seed, bases)
        self.wall = j.asarray(wall)
        self.occupied = j.asarray(wall[..., None] > np.arange(LEVELS))
        cells = np.clip((points / spacing[:2]).astype(int), 0, GRID - 1)
        self.ix = j.asarray(cells[:, 0] * GRID + cells[:, 1])
        dist, snr = propagation(wall, spacing, points)
        self.dist = j.asarray(dist, j.float32)
        self.snr = j.asarray(snr, j.float32)
        self.moves = j.asarray(MOVES)
        length = j.linalg.norm(self.moves * self.spacing, axis=-1)
        self.time = DT - length / 18.0
        self.cost = (energy_cost(True, length) + j.maximum(self.moves[:, 2], 0) * 12 * RISE) / 1e3

    def reset(self, key):
        d, n = self.c.drones, self.c.points
        k0, k1 = jax.random.split(key)
        offered = jax.random.uniform(k0, (n,), minval=130.0, maxval=260.0)
        shadow = jax.random.normal(k1, (n,)) * 2.0
        return State(
            self.bases,
            j.full(d, self.c.battery, j.float32),
            offered,
            offered,
            shadow,
            j.array(0.0),
            j.array(0.0),
        )

    def options(self, s):
        proposed = s.pos[:, None] + self.moves
        clipped = proposed.clip(0, j.array([GRID - 1, GRID - 1, LEVELS - 1]))
        x, y, z = clipped.transpose(2, 0, 1)
        active = s.battery >= self.cost[0]
        blocked = (proposed != clipped).any(-1) | self.occupied[x, y, z]
        enough = s.battery[:, None] >= self.cost
        valid = (~blocked & enough & active[:, None]) | ((~active[:, None]) & (j.arange(ACTIONS) == 0))
        pos = j.where(valid[..., None], clipped, s.pos[:, None])
        index = (pos[..., 0] * GRID + pos[..., 1]) * LEVELS + pos[..., 2]
        energy = j.minimum(s.battery[:, None], self.cost) * active[:, None]
        time = self.time * enough * ~blocked * active[:, None]
        return Options(pos, valid, energy, time, self.dist[index], self.snr[index] + s.shadow)

    def step(self, s, action, options=None):
        if options is None:
            options = self.options(s)
        d = self.c.drones
        pos, valid, cost, time, dist, snr = (x[j.arange(d), action] for x in options)
        pending = s.remaining > 1e-4
        visible = (dist <= 350) & pending & (time[:, None] > 0)
        assigned = j.argmax(j.where(visible, snr, -j.inf), axis=0)
        serve = visible & (assigned == j.arange(d)[:, None])
        share = time / j.maximum(serve.sum(-1), 1)
        capacity = 2.5 * j.log2(1 + 10 ** (snr / 10)) * share[:, None]
        tx = serve * j.minimum(s.remaining, capacity)
        decoded = snr >= self.c.snr_db
        received = tx * decoded
        amount = received.sum(-1)
        attempted = tx.sum(-1)
        dropped = attempted - amount
        communication = amount * 0.001
        # Reserve transmission energy so collection never exceeds usable charge.
        factor = j.clip((s.battery - cost) / j.maximum(communication, 1e-7), 0.0, 1.0)
        amount = amount * factor
        cost = cost + communication * factor
        remaining = j.maximum(0.0, s.remaining - (received * factor[:, None]).sum(0))
        nxt = State(
            pos,
            s.battery - cost,
            remaining,
            s.offered,
            s.shadow,
            s.dropped + dropped.sum(),
            s.collisions + (~valid).sum(),
        )
        success = amount / j.maximum(amount + dropped, 1e-6)
        reward = (amount / j.maximum(cost, 1e-6) * success).mean() * fairness(nxt) - 0.5 * (~valid).mean()
        return nxt, reward, (nxt.battery < self.cost[0]).all() | (remaining.sum() <= 1e-3)

    def image(self, s):
        residual = j.zeros(GRID * GRID).at[self.ix].add(s.remaining / 200.0)
        demand = (
            j.zeros_like(self.occupied, dtype=j.float32).at[:, :, 0].set(residual.reshape(GRID, GRID))
        )
        pos = j.zeros_like(demand).at[tuple(s.pos.T)].add(s.battery / self.c.battery)
        return j.stack((self.occupied, demand, pos), -1)

    def observe(self, s):
        opt = self.options(s)
        available = (opt.distance <= 350) & (s.remaining > 1e-4)
        feasible = available & (opt.snr >= self.c.snr_db)
        count = available.sum(-1)
        capacity = (
            2.5 * j.log2(1 + 10 ** (opt.snr / 10)) * opt.time[..., None] / j.maximum(count[..., None], 1)
        )
        gain = (feasible * j.minimum(s.remaining, capacity)).sum(-1)
        mass = (feasible * s.remaining).sum(-1)
        nearby = (s.remaining * j.exp(-opt.distance / 250.0)).sum(-1)
        separation = j.linalg.norm((opt.pos[:, :, None] - s.pos) * self.spacing, axis=-1)
        sep = (separation + 1e5 * j.eye(self.c.drones)[:, None, :]).min(-1).clip(max=800)
        heights = opt.pos[..., 2]
        features = j.stack(
            (
                gain / 100.0,
                mass / 500.0,
                nearby / 2000.0,
                count / 8.0,
                sep / 500.0,
                heights / 3.0,
                opt.time / DT,
                opt.energy / 3.0,
                j.broadcast_to(s.battery[:, None] / self.c.battery, count.shape),
            ),
            -1,
        )
        return (self.image(s), features, opt.valid), opt


def fairness(s):
    amount = s.offered - s.remaining
    return amount.sum() ** 2 / j.maximum(len(amount) * j.square(amount).sum(), 1e-6)


def metrics(scene, s):
    taken = (s.offered - s.remaining).sum()
    used = (scene.c.battery - s.battery).sum()
    fair = fairness(s)
    return {
        "collection": taken / s.offered.sum(),
        "fairness": fair,
        "coverage": (s.remaining < s.offered).mean(),
        "energy_kj": used,
        "efficiency": taken * fair / j.maximum(used, 1e-6),
        "received_mb": taken,
        "dropped_mb": s.dropped,
        "collisions": s.collisions,
    }
