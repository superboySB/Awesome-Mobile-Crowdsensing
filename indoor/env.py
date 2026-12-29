"""Five vehicles inspect periodic fingerprint queues on the F3/F4 action graph."""

from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from .data import SHAFTS, distances, load

A, T, P = 5, 250, 125
K = 28


class State(NamedTuple):
    t: jax.Array
    node: jax.Array
    prev: jax.Array
    initial: jax.Array
    remaining: jax.Array
    visits: jax.Array
    last: jax.Array
    collected: jax.Array
    age: jax.Array
    stale: jax.Array
    lock: jax.Array
    last_ride: jax.Array
    rides: jax.Array
    bridges: jax.Array


class World:
    def __init__(self):
        nodes, poi, demand, edges, served, lift, self.start = load()
        self.n = len(poi)
        self.nodes = j.asarray(nodes)
        self.poi = j.asarray(poi)
        self.init = j.asarray(demand)
        self.valid = j.asarray(edges >= 0)
        self.dest = j.asarray(np.where(edges >= 0, edges, np.arange(len(nodes))[:, None]), j.int32)
        self.lift = j.asarray(lift)
        self.service = j.asarray(served)
        self.dist = j.asarray(distances(edges, served, self.n))
        nearest = np.argmin(((poi[:, None, 1:] - SHAFTS[poi[:, 0]]) ** 2).sum(-1), -1)
        self.zones = jax.nn.one_hot(poi[:, 0] * 6 + nearest, 12)
        # Cache each node's reachable data in a single future move.
        hood = np.full((len(nodes), max(len(np.unique(x)) for x in served)), self.n, np.int32)
        for i, idx in enumerate(served):
            cols = np.unique(idx)
            hood[i, : len(cols)] = cols
        self.hood = j.asarray(hood)

    def reset(self, key, noise=5.0):
        err = (jax.random.uniform(key, self.init.shape) - 0.5) * noise
        initial = j.maximum(0.0, self.init + j.trunc(err))
        pos = j.full(A, self.start, j.int32)
        return State(
            j.array(0),
            pos,
            pos,
            initial,
            initial,
            j.zeros((2, self.n), j.int32),
            j.zeros(self.n, j.int32),
            j.zeros(2),
            j.array(0.0),
            j.array(0.0),
            j.zeros(12, bool),
            j.full(A, -1000),
            j.array(0),
            j.array(0),
        )

    def observe(self, s):
        loc = self.nodes[s.node]
        relative = self.poi[None, :, 1:] - loc[:, None, 1:]
        same = self.poi[None, :, 0] == loc[:, None, 0]
        near = ((relative >= -50) & (relative < 50)).all(-1)
        amount = j.where(same, j.where(near, s.remaining, (s.remaining > 0) * 1.0), 0.0)
        extra = j.concatenate([j.zeros(5), loc.ravel(), s.t[None]])
        return j.concatenate((amount, j.broadcast_to(extra, (A, len(extra)))), -1)

    def step(self, s, actions):
        period = s.t // P
        now = s.t + 1
        legal = self.valid[s.node, actions]
        actions = j.where(legal, actions, 12)
        node = self.dest[s.node, actions]
        stops = self.service[s.node, actions]
        riding = (actions == 25) | (actions == 26)

        # Demand is unchanged between observation and service. New supply appears
        # after move 125 so exactly 125 decisions get access to each period.
        def collect(remaining, targets):
            volume = j.append(remaining, 0.0)[targets]
            before = j.concatenate((j.zeros(1), j.cumsum(volume)[:-1]))
            take = j.minimum(volume, j.maximum(0.0, 175.0 - before))
            valid = (targets < self.n) & (before < 175)
            updated = remaining.at[targets].add(-take, mode="drop")
            return updated, (take, valid)

        remaining, (taken, valid) = jax.lax.scan(collect, s.remaining, stops)
        volume = taken.sum(-1)
        visits = s.visits.at[period, stops].add(valid.astype(j.int32), mode="drop")
        last = s.last.at[stops].max(j.where(valid, now, 0), mode="drop")
        age = now - last
        # One elevator subsidy per shaft and destination floor, per period.
        zone = self.nodes[node, 0] * 6 + j.maximum(self.lift[s.node], 0)
        available = remaining @ self.zones
        recent = now - s.last_ride <= P / 2

        def elevator(lock, info):
            ride, k, cool = info
            grant = ride & ~lock[k] & ~cool
            delta = available[k] - available[(k + 6) % 12]
            pay = j.where(ride & (now <= T - 20), j.where(grant, delta, -40.0), 0.0)
            return lock.at[k].set(lock[k] | grant), pay

        lock, bonus = jax.lax.scan(elevator, s.lock, (riding, zone, recent))
        refresh = now == P
        nxt = State(
            now,
            node,
            s.node,
            s.initial,
            j.where(refresh, self.init, remaining),
            visits,
            last,
            s.collected.at[period].add(volume.sum()),
            s.age + age.mean(),
            s.stale + (age > 166).mean(),
            j.where(refresh, False, lock),
            j.where(riding, now, s.last_ride),
            s.rides + riding.sum(),
            s.bridges + (actions == 27).sum(),
        )
        return nxt, (volume, bonus, j.where(valid, stops, self.n), taken)

    def summary(self, s):
        supply = s.initial.sum() + self.init.sum()
        coverage = s.visits > 0
        return {
            "collected": s.collected.sum() / supply,
            "violation": 1 - coverage.mean(),
            "repeat": coverage.all(0).mean(),
            "first": s.collected[0] / s.initial.sum(),
            "second": s.collected[1] / self.init.sum(),
            "f3": coverage[:, :198].mean(),
            "f4": coverage[:, 198:].mean(),
            "aoi": s.age / T,
            "stale": s.stale / T,
            "rides": s.rides,
            "bridges": s.bridges,
        }
