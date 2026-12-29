"""Six-drone collection with exogenous participants, charging, and building collisions."""

from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from .data import load

A, T, E = 6, 100, 20.0
EPS = 1.0e-5


class State(NamedTuple):
    t: jax.Array
    xy: jax.Array
    energy: jax.Array
    initial: jax.Array
    remaining: jax.Array
    human: jax.Array
    visits: jax.Array
    move_cost: jax.Array
    collect_cost: jax.Array
    charged: jax.Array
    hits: jax.Array
    complete: jax.Array


def crossing(p, q, a, b):
    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    p, q = p[:, None], q[:, None]
    bound = (
        j.maximum(j.minimum(p, q), j.minimum(a, b)) <= j.minimum(j.maximum(p, q), j.maximum(a, b))
    ).all(-1)
    both = (cross(q - p, a - p) * cross(q - p, b - p) <= 0) & (
        cross(b - a, p - a) * cross(b - a, q - a) <= 0
    )
    return (bound & both).any(-1)


def jain(x):
    return x.sum() ** 2 / j.maximum(x.size * (x * x).sum(), EPS)


def rasters(size, poi, stations, walls):
    """Index PoIs in range of each cell. Reuse the upstream occupancy bitmap."""
    grid = (np.moveaxis(np.indices((400, 400)), 0, -1) + 0.5) * size / 400
    plane = np.zeros((400, 400, 2), np.float32)
    x, y = (stations / size * 400).astype(int).T
    plane[x, y, 0] = 1
    plane[walls[0], walls[1], 1] = -1
    cells = []
    for i, p in enumerate(poi):
        lo = np.maximum(0, ((p - 60) / size * 400).astype(int))
        hi = np.minimum(400, ((p + 60) / size * 400).astype(int) + 1)
        index = np.s_[lo[0] : hi[0], lo[1] : hi[1]]
        a, b = np.where(((grid[index] - p) ** 2).sum(-1) < 60**2)
        cells.append(np.stack((a + lo[0], b + lo[1], np.full_like(a, i)), -1))
    x, y, k = np.concatenate(cells).T
    idx = x * 400 + y
    order = np.argsort(idx, kind="stable")
    _, start, n = np.unique(idx[order], return_index=True, return_counts=True)
    slots = np.arange(len(x)) - np.repeat(start, n)
    table = np.full((400, 400, n.max()), len(poi), np.int32)
    table[x[order], y[order], slots] = k[order]
    return j.asarray(table), j.asarray(plane)


class World:
    def __init__(self, name):
        self.name = name
        size, poi, stations, self.polygons, values, people, visits, walls = load(name)
        self.ids, self.plane = rasters(size, poi, stations, walls)
        self.size = j.asarray(size, j.float32)
        self.sites = j.asarray(stations, j.float32)
        self.poi = j.asarray(poi, j.float32)
        self.values = j.asarray(values, j.float32)
        self.people = j.asarray(people, j.float32)
        self.humans = j.asarray(visits, j.float32)
        self.arrivals = j.asarray(np.diff(visits, axis=0, prepend=0) * 0.25, j.float32)
        self.edges = (
            j.asarray(np.concatenate(self.polygons), j.float32),
            j.asarray(np.concatenate([np.roll(poly, 1, axis=0) for poly in self.polygons]), j.float32),
        )
        self.offset = j.moveaxis(j.indices((20, 20)), 0, -1) - 10

    def reset(self, key, variation=0.0):
        demand = self.values + variation * jax.random.uniform(
            key, self.values.shape, minval=-1.0, maxval=1.0
        )
        demand = j.clip(demand, 8.0, 12.0)
        return State(
            j.array(0),
            j.broadcast_to(self.size * 0.5, (A, 2)),
            j.full(A, E),
            demand,
            demand,
            j.zeros_like(demand),
            j.zeros_like(demand),
            *[j.zeros(A)] * 4,
            j.array(False),
        )

    def observe(self, s):
        # Exact 20x20 crop around the aircraft at 400x400 resolution.
        cell = (s.xy / self.size * 400).astype(j.int32)
        ij = cell[:, None, None, :] + self.offset
        inside = ((ij >= 0) & (ij < 400)).all(-1)
        x, y = j.moveaxis(j.clip(ij, 0, 399), -1, 0)
        volume = j.append(s.remaining, 0.0)[self.ids[x, y]].sum(-1) / 12.0
        station, wall = j.moveaxis(self.plane[x, y], -1, 0)
        # The released positions start with the first 30-second sample.
        people = j.clip((self.people[j.maximum(s.t - 1, 0)] / self.size * 400).astype(j.int32), 0, 399)
        local = people - cell[:, None] + 10
        heat = j.zeros((A, 20, 20))
        valid = ((local >= 0) & (local < 20)).all(-1)
        local = j.where(valid[..., None], local, 20)
        heat = heat.at[j.arange(A)[:, None], local[..., 0], local[..., 1]].set(1.0, mode="drop")
        energy = j.zeros_like(heat).at[:, 10, 10].set(s.energy)
        image = j.stack((volume, station, heat, energy, wall), -1) * inside[..., None]
        loc = j.clip((s.xy / self.size * 14).astype(j.int32), 0, 13)
        return image, loc

    def step(self, s, action):
        # The sampler uses an unbounded Gaussian. Limit displacement, not log-probability.
        norm = j.linalg.norm(action, axis=-1)
        delta = action * (100 / j.maximum(norm, 2**0.5))[:, None]
        end = s.xy + delta
        inside = ((end >= 0) & (end < self.size)).all(-1)
        hit = ((~inside) | crossing(s.xy, end, *self.edges)) & (s.energy > EPS)
        need = 0.01 * j.linalg.norm(delta, axis=-1)
        move = (s.energy > EPS) & (~hit) & (s.energy >= need)
        xy = j.where(move[:, None], end, s.xy)
        move_cost = j.where(move, need, 0.0)
        energy = s.energy - move_cost
        active = (energy > EPS) & ~hit
        dock = active & (((xy[:, None] - self.sites) ** 2).sum(-1) < 20**2).any(-1)
        charged = j.where(dock, E - energy, 0.0)
        energy += charged
        nearby = (((xy[:, None] - self.poi) ** 2).sum(-1) < 60**2) & active[:, None]

        # Resolve air-air contention in source UID order. Any positive
        # transfer preempts pedestrian service at that PoI in this slot.
        def collect(carry, inputs):
            locked, visits = carry
            close, budget = inputs
            attempt = close & ~locked
            demand = j.where(attempt, j.minimum(s.remaining, 5.0), 0.0)
            before = j.concatenate((j.zeros(1), j.cumsum(demand)[:-1]))
            take = j.minimum(demand, j.maximum(0.0, budget * 10 - before))
            visits += attempt & (before <= budget * 10)
            return (locked | (take > 0), visits), take

        (locked, visits), take = jax.lax.scan(
            collect, (j.zeros_like(s.remaining, bool), s.visits), (nearby, energy)
        )
        dc = take.sum(-1)
        collect_cost = dc * 0.1
        remaining = j.maximum(0.0, s.remaining - take.sum(0))
        human = j.where(locked, 0.0, j.minimum(remaining, self.arrivals[s.t]))
        energy = j.maximum(energy - collect_cost, 0.0)
        nxt = State(
            s.t + 1,
            xy,
            energy,
            s.initial,
            remaining - human,
            s.human + human,
            visits,
            s.move_cost + move_cost,
            s.collect_cost + collect_cost,
            s.charged + charged,
            s.hits + hit,
            (energy.sum() < EPS) | (s.t + 1 >= T),
        )
        fair = jain(visits + self.humans[s.t])
        reward = (
            j.clip(3 * fair * dc / (move_cost + collect_cost + EPS), 0, 10)
            - 0.1 * hit
            + 0.5 * j.where(charged >= 6, charged, 0.0)
        )
        nxt = jax.tree.map(lambda old, new: j.where(s.complete, old, new), s, nxt)
        return nxt, j.where(s.complete, 0.0, reward), j.where(s.complete, 0.0, take)

    def summary(self, s):
        total = s.initial.sum()
        volume = s.initial - s.remaining
        dcr = volume.sum() / total
        human = s.human.sum() / total
        solo = j.minimum(self.humans[-1] * 0.25, s.initial).sum() / total
        fair = jain(volume / s.initial)
        coop = dcr - (solo - human)
        move = s.move_cost.sum()
        refill = s.charged.sum()
        collect = s.collect_cost.sum()
        efficiency = j.where(move > EPS, dcr * coop * fair * (A * E + refill) / j.maximum(move, EPS), 0.0)
        return {
            "dcr": dcr,
            "human": human,
            "drone": dcr - human,
            "solo": solo,
            "fairness": fair,
            "coop": coop,
            "move": move,
            "collect": collect,
            "charge": refill,
            "hit": s.hits.sum(),
            "ecr": (move + collect) / (A * E + refill),
            "efficiency": efficiency,
            "steps": s.t,
        }


def preflight(w, s, cmd):
    """Check each proposed command against static geometry. Reject a segment before executing it."""
    length = j.linalg.norm(cmd, axis=-1)
    delta = cmd * (100 / j.maximum(length, 2**0.5))[:, None]
    end = s.xy + delta
    outside = ((end < 0) | (end >= w.size)).any(-1)
    blocked = (outside | crossing(s.xy, end, *w.edges)) & (s.energy > 1e-5) & ~s.complete
    return j.where(blocked[:, None], 0.0, cmd), blocked
