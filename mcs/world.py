"""One air-ground team, in metres, joules and 15 s slots. Batch with jax.vmap."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from .data import load_scene

DT = 15
DIR = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


@dataclass(frozen=True)
class Config:
    city: str = "kaist"
    mode: str = "mobile"
    horizon: int = 120
    limit: int = 0
    drones: int = 2
    cars: int = 2
    interval: int = 30
    road: bool = False
    road_map: int = 0
    staging: str = "central"
    dispatch: str = "nearest"
    peers: bool = False  # Opt in to the corrected nearest-peer feature for newly trained actors.
    relay: float = 500.0  # 0 = direct uplink
    battery: float = 359640.0
    charging: bool = False
    reserve: bool = False
    radio: str = "range"
    pd: bool = False
    jitter: float = 0.12
    data_seed: int = 0
    legacy_grid: bool = False

    @property
    def agents(self):
        return self.drones + self.cars

    @property
    def threshold(self):
        return 10 if self.city == "kaist" else 30

    def __post_init__(self):
        if self.legacy_grid and self.city != "sf":
            raise ValueError("Only SF has a legacy grid")
        if self.staging not in ("central", "area", "connected", "coverage"):
            raise ValueError("Unknown staging policy")
        if self.dispatch not in ("nearest", "relay"):
            raise ValueError("Unknown dispatch policy")
        if self.reserve and not (self.charging and self.drones and self.pd and self.city == "kaist"):
            raise ValueError("Reserve control requires KAIST UAVs, PD and charging stations")
        if self.dispatch == "relay" and not (
            self.road and self.city == "kaist" and self.cars and self.drones and self.relay
        ):
            raise ValueError("Relay dispatch requires a mixed team with KAIST roads and a relay link")
        if self.staging != "central" and not (self.road and self.cars and self.city == "kaist"):
            raise ValueError("Vehicle staging requires KAIST roads and at least one car")
        if min(self.drones, self.cars, self.interval, self.relay, self.jitter) < 0 or not self.agents:
            raise ValueError("Need at least one vehicle and nonnegative parameters")
        if self.battery <= 0 or self.horizon < 1 or self.jitter > 0.5:
            raise ValueError("Invalid battery, horizon or jitter")
        if self.radio not in ("range", "sinr", "scheduled"):
            raise ValueError("Unknown radio")


class State(NamedTuple):
    t: jax.Array
    pos: jax.Array
    velocity: jax.Array
    node: jax.Array
    energy: jax.Array
    age: jax.Array
    source_age: jax.Array
    events: jax.Array
    served: jax.Array
    wait: jax.Array


def distance(x):
    return j.sqrt(j.sum(x * x, -1) + 1e-8)


def straight(hard, smooth):
    """Exactly hard in the forward pass, with the surrogate Jacobian in reverse."""
    return jax.lax.stop_gradient(hard) + (smooth - jax.lax.stop_gradient(smooth))


def pd_motion(command, velocity):
    """Saturated movement for a PD primitive given the previous velocity."""
    delta = 0.9 * command - 0.15 * DT * velocity
    move = delta / j.maximum(1.0, distance(delta) / (18 * DT))[..., None]
    return move.at[..., 0, :].set(0.0)


def energy_cost(drone, travelled):
    """Rotorcraft and car power from crowd_sim_step.cu, with nonnegative dwell."""
    v = 18.0
    ratio = v**2 / (2 * 4.03**2)
    flight = (
        79.8563 * (1 + 3 * (v / 120) ** 2)
        + 88.6279 * (np.sqrt(1 + ratio**2) - ratio) ** 0.5
        + 0.5 * 0.6 * 1.225 * 0.05 * 0.503 * v**3
    )
    move = j.minimum(travelled / j.where(drone, v, 8.0), DT)
    return j.where(drone, flight, (17.49 + 7.4) * 8) * move + j.where(drone, 79.8563 + 88.6279, 17.49) * (
        DT - move
    )


def crosses(start, end, boxes):
    """Closed segment / axis-aligned box intersection, including corner contacts."""
    delta = (end - start)[..., None, :]
    inset = start[..., None, :]
    parallel = delta == 0
    safe = j.where(parallel, 1.0, delta)
    lo, hi = boxes[:, :2], boxes[:, 2:]
    a, b = (lo - inset) / safe, (hi - inset) / safe
    near = j.where(parallel, -j.inf, j.minimum(a, b)).max(-1)
    far = j.where(parallel, j.inf, j.maximum(a, b)).min(-1)
    miss = (parallel & ((inset < lo) | (inset > hi))).any(-1)
    return ((j.maximum(near, 0) <= j.minimum(far, 1)) & ~miss).any(-1)


class World:
    def __init__(self, config=Config(), scene=None):
        c = self.c = config
        if scene is None:
            scene = load_scene(
                c.city,
                c.mode,
                c.horizon,
                c.limit,
                c.data_seed,
                road_map=c.road_map,
                legacy_grid=c.legacy_grid,
            )
        self.map = jax.tree.map(j.asarray, scene)
        self.n = scene.xy.shape[1]
        self.air = j.arange(c.agents) < c.drones
        self.speed = j.where(self.air, 18.0, 8.0)
        self.radius = (
            j.where(self.air, 200.0, 200.0) if c.city == "kaist" else j.where(self.air, 500.0, 250.0)
        )
        self.when = (
            j.repeat(
                j.arange(c.interval, c.horizon, c.interval, dtype=j.int32),
                max(1, c.agents - 1),
            )
            if c.interval
            else j.zeros(0, j.int32)
        )
        self.e = self.when.size
        dirs = j.asarray(DIR, j.float32)
        self.steps = self.speed[:, None, None] * DT * dirs[None] / j.maximum(distance(dirs), 1.0)[:, None]
        centers = scene.extent * np.array([[0.5, 0.5], [0.2, 0.2], [0.2, 0.8], [0.8, 0.2], [0.8, 0.8]])
        if c.road:
            centers = scene.nodes[np.linalg.norm(scene.nodes[None] - centers[:, None], axis=-1).argmin(1)]
        self.stations = j.asarray(centers, j.float32) if c.charging else j.zeros((0, 2))
        # A shortest-path table for the KAIST action features. Keep the
        # static graph outside the scan. Large SF graphs use sparse neighbors
        # and physical progress, without allocating a dense all-pairs table.
        self.road_steps = None
        self.start_nodes = None
        if c.road and c.city == "kaist" and c.cars and (self.e or c.staging != "central"):
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import shortest_path

            a, b = scene.edges.T
            graph = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(scene.nodes),) * 2)
            self.road_steps = j.asarray(shortest_path(graph, directed=False, unweighted=True), j.float32)
            if c.staging != "central":
                from .deployment import sites

                radius = (
                    max(float(self.radius[-1]), float(self.radius[0]) + c.relay)
                    if self.mixed
                    else float(self.radius[-1])
                )
                steps = np.asarray(self.road_steps)
                eligible = None
                if c.staging in ("connected", "coverage"):
                    eligible = np.isfinite(steps).sum(1) >= (3 if c.staging == "connected" else 1)
                    if c.charging:
                        eligible &= np.asarray(self.station_distance(self.map.nodes)) > 100.0
                self.start_nodes = j.asarray(
                    sites(
                        scene.nodes,
                        scene.extent,
                        steps,
                        c.cars,
                        radius,
                        eligible,
                        coverage=c.staging == "coverage",
                    )
                )

    @property
    def mixed(self):
        return self.c.drones > 0 and self.c.cars > 0 and self.c.relay > 0

    def reset(self, key):
        c, m = self.c, self.map
        k, e = jax.random.split(key)
        pos = (0.5 + c.jitter * jax.random.uniform(k, (c.agents, 2), minval=-1.0, maxval=1.0)) * m.extent
        if m.zones.size:
            pos = j.where((self.air & crosses(pos, pos, m.zones))[:, None], m.extent * 0.5, pos)
        node = j.zeros(c.cars, j.int32)
        if c.road and c.cars:
            node = (
                distance(pos[c.drones :, None] - m.nodes).argmin(-1)
                if self.start_nodes is None
                else self.start_nodes
            )
            pos = j.concatenate((pos[: c.drones], m.nodes[node]))
        return State(
            j.array(0, j.int32),
            pos,
            j.zeros_like(pos),
            node,
            j.full(c.agents, c.battery, j.float32),
            j.ones(self.n),
            j.ones(self.n),
            jax.random.uniform(e, (self.e, 2)) * m.extent,
            j.zeros(self.e),
            j.zeros(self.e),
        )

    def pending(self, s):
        return (s.t >= self.when) * (1 - s.served)

    def options(self, s):
        """Endpoint, valid mask and propulsive cost of each action before sampling."""
        c, m, d = self.c, self.map, self.c.drones
        step = self.steps
        if c.pd:
            # Saturated discrete proportional position / derivative velocity feedback.
            step = j.where(
                self.air[:, None, None],
                pd_motion(step, s.velocity[:, None]),
                step,
            )
        dest = s.pos[:, None] + step
        if c.road and c.cars:
            dest = j.concatenate((dest[:d], m.nodes[m.neighbors[s.node]]))
        valid = ((dest >= 0) & (dest <= m.extent)).all(-1)
        if m.zones.size:
            valid &= ~(self.air[:, None] & crosses(s.pos[:, None], dest, m.zones))
        travel = distance(dest - s.pos[:, None])
        cost = energy_cost(self.air[:, None], travel)
        valid &= (travel > 0.01) & (cost <= s.energy[:, None])
        return dest, valid.at[:, 0].set(True), cost

    def station_distance(self, x):
        return distance(x[..., None, :] - self.stations).min(-1)

    def advance(self, s, action, options=None, probs=None):
        """Choose one valid action per vehicle. An illegal request becomes hold."""
        c, m, d = self.c, self.map, self.c.drones
        dest, mask, costs = self.options(s) if options is None else options
        idx = j.arange(c.agents)
        act = j.where((action >= 0) & (action < 9) & mask[idx, action], action, 0)
        pos, cost = dest[idx, act], costs[idx, act]
        if probs is not None:
            mix = straight(jax.nn.one_hot(act, 9), probs)
            # Keep translation gradients between discrete road junctions.
            delta = jax.lax.stop_gradient(dest - s.pos[:, None])
            pos = straight(pos, s.pos + (mix[..., None] * delta).sum(1))
            cost = (costs * mix).sum(1)
        node = m.neighbors[s.node, act[d:]] if c.road else s.node
        charging = (
            ((act == 0) & (self.station_distance(pos) <= 100.0)) if c.charging else j.zeros_like(act, bool)
        )
        live = (s.energy >= cost) & ~charging
        used = j.where(charging, 0.0, j.minimum(s.energy, cost))
        energy = j.minimum(c.battery, s.energy - used + charging * (DT * 1500.0))
        pending = self.pending(s)
        targets = j.concatenate((m.xy[s.t + 1], s.events))
        dist = distance(pos[:, None] - targets)
        relay = j.zeros((d, c.cars), bool)
        link = live
        if self.mixed:
            r = j.where(live[None, d:], distance(pos[:d, None] - pos[d:]), 1e6)
            nearest = r.min(-1)
            link = live & j.concatenate((nearest <= c.relay, j.ones(c.cars, bool)))
            relay = (r.argmin(-1)[:, None] == j.arange(c.cars)) & link[:d, None]
        possible = (dist <= self.radius[:, None]) & link[:, None]
        if c.radio != "range":
            from .radio import schedule, uplink

            active = j.concatenate((m.arrivals[s.t] | (s.age > s.source_age), pending > 0))
            possible &= active[None]
            if c.radio == "scheduled":
                priority = j.concatenate((s.age * m.weights, s.wait + c.horizon + 1))
                possible = schedule(possible, priority)
            possible, _ = uplink(dist, possible, d, c.city)
        ok = possible.any(0)
        owner = j.where(possible, dist, j.inf).argmin(0)
        hits = ok.astype(j.float32)
        if probs is not None:
            gate = live.astype(j.float32)
            if self.mixed:
                gate = gate.at[:d].multiply(jax.nn.sigmoid((c.relay - nearest) / 65.0))
            soft = jax.nn.sigmoid((self.radius[:, None] - dist) / 48.0) * gate[:, None]
            hits = straight(hits, 1 - j.prod(1 - soft, 0))
        source_age = j.where(m.arrivals[s.t], 1.0, s.source_age + 1)
        gain = (s.age + 1 - source_age) * hits[: self.n]
        age = s.age + 1 - gain
        responded = pending * hits[self.n :]
        nxt = State(
            s.t + 1,
            pos,
            (pos - s.pos) / DT,
            node,
            energy,
            age,
            source_age,
            s.events,
            s.served + responded,
            s.wait + pending,
        )
        delivered = j.concatenate((gain > 0, responded > 0))
        links = (idx[:, None] == owner) & delivered
        # Each new sample is credited exactly once. Relay credit is separate.
        weighted = gain * m.weights
        local = links[:, : self.n] @ weighted / self.n + links[:, self.n :].sum(-1) * 0.5
        local = local.at[d:].add(local[:d] @ relay)
        stats = {
            "aoi": age.mean(),
            "violation": (age > c.threshold).mean(),
            "freshness": 1 - (j.minimum(age / c.threshold, 1.0) ** 2).mean(),
            "coverage": (gain > 0).mean(),
            "energy": used.sum() / 1000,
            "recharged": j.where(charging, energy - s.energy, 0).sum() / 1000,
            "charging": charging.sum().astype(j.float32),
            "pending": pending.sum(),
            "replies": responded.sum(),
            "alive": (energy > 0).mean(),
            "connected": link.mean(),
            "collected": (gain > 0).sum(),
            "weighted_aoi": j.average(age, weights=m.weights),
        }
        reward = (
            weighted.sum() / m.weights.sum()
            - 0.025 * stats["weighted_aoi"]
            - 0.12 * pending.sum()
            + 1.5 * stats["replies"]
            - 0.008 * stats["energy"]
        )
        if self.e:
            # Progress toward active calls, including calls outside sensing range.
            before = distance(s.pos[:, None] - s.events).min(0)
            progress = (before - dist[:, self.n :].min(0)) / 270.0
            reward += 0.25 * (progress * pending).sum()
        return (
            nxt,
            reward,
            local,
            stats,
            links,
            relay & links[:d].any(-1, keepdims=True),
        )
