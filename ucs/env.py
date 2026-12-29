"""UCS radio, flight and FIFO service. Coordinates in metres and times in seconds."""

from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from .data import load

T, DT, AGENTS, ACTIONS = 240, 20.0, 3, 13
JOULES = 719280.0
D = 150 / np.sqrt(2)
MOVE = np.asarray(
    [
        (0, 0),
        (-D, D),
        (0, 150),
        (D, D),
        (-150, 0),
        (150, 0),
        (-D, -D),
        (0, -150),
        (D, -D),
        (0, 400),
        (0, -400),
        (400, 0),
        (-400, 0),
    ],
    np.float32,
)


class State(NamedTuple):
    t: jax.Array
    pos: jax.Array
    energy: jax.Array
    done: jax.Array  # completed FIFO packets per PoI
    last: jax.Array  # last service start time, as in the upstream threshold metric
    delta: jax.Array


def rate(horizontal2):
    """Mbit/s. Preserve the source's radian elevation and dB conversion."""
    angle = j.arctan2(100.0, j.sqrt(horizontal2))
    loss = 54.05 + 10 * j.log10(horizontal2 + 100**2) - 19.9 / (1 + 4.88 * j.exp(-0.43 * (angle - 4.88)))
    return 20 * j.log2(1 + 10 ** ((94 - loss) / 10))


def energy(travel):
    v = 20.0
    induced = v**2 / (2 * 4.03**2)
    flying = (
        58.06 * (1 + 3 * (v / 120) ** 2)
        + 79.76 * (np.sqrt(1 + induced**2) - induced) ** 0.5
        + 0.5 * 0.2 * 1.225 * 0.05 * 0.503 * v**3
    )
    return flying * travel + (58.06 + 79.76) * (DT - travel)


def intersects(p, q, polygons):
    """Closed segment test against the four edges of each upstream quadrilateral."""

    def cross(x, y):
        return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]

    a, b = polygons, j.roll(polygons, 1, axis=1)
    p, q = p[..., None, None, :], q[..., None, None, :]
    bbox = (j.maximum(j.minimum(p, q), j.minimum(a, b)) <= j.minimum(j.maximum(p, q), j.maximum(a, b))).all(
        -1
    )
    test = (cross(q - p, a - p) * cross(q - p, b - p) <= 0) & (
        cross(b - a, p - a) * cross(b - a, q - a) <= 0
    )
    return (test & bbox).any((-1, -2))


class City:
    def __init__(self, name):
        self.name = name
        config, arrival, xy, weights = load(name)
        self.size = j.asarray([config["map_x"], config["map_y"]], j.float32) * 100
        self.start = j.asarray(config["init_position"][:AGENTS], j.float32) * 100
        self.zones = j.asarray(config["obstacle"], j.float32).reshape(-1, 4, 2) * 100
        self.points = j.asarray(xy, j.float32) * self.size
        self.w = j.asarray(weights, j.float32)
        self.n = len(xy)
        self.arrived = j.asarray(arrival.cumsum(1).T, j.int32)
        # Index k denotes k served records. First generation time follows
        # the upstream sentinel of -1 second. Pad by repeating the final arrival.
        stamps = np.full((self.n, T + 1), -1.0)
        for row, flags in zip(stamps, arrival, strict=True):
            times = DT * np.flatnonzero(flags)
            row[1 : len(times) + 1] = times
            row[len(times) + 1 :] = times[-1]
        # Prefix sum of interarrival times times their packet indices, for
        # integrating the exact sawtooth area without an inner packet loop.
        moment = np.cumsum(np.diff(stamps, axis=-1) * np.arange(T), axis=1)
        self.stamps = j.asarray(stamps, j.float32)
        self.moment = j.asarray(np.pad(moment, ((0, 0), (1, 0))), j.float32)
        self.move = j.asarray(MOVE)
        self.flight = j.asarray(np.linalg.norm(MOVE, axis=1) / 20)
        self.cost = energy(self.flight)

    def reset(self, key, jitter=0.0):
        p = self.start + jitter * jax.random.uniform(key, self.start.shape, minval=-1.0, maxval=1.0)
        p = j.where(intersects(self.start, p, self.zones)[:, None], self.start, p)
        return State(
            j.array(0),
            p,
            j.full(AGENTS, JOULES),
            j.zeros(self.n, j.int32),
            j.zeros(self.n),
            j.zeros_like(p),
        )

    def options(self, s):
        dest = s.pos[:, None] + self.move
        ok = ((dest >= 0) & (dest <= self.size)).all(-1)
        ok &= ~intersects(s.pos[:, None], dest, self.zones)
        return dest, (ok & (s.energy[:, None] >= self.cost)).at[:, 0].set(True)

    def serve(self, counts, last, dist2, available, travel, clock):
        """Serve the nearest 10 nonempty queues, at most 50 records each.

        Rate decreases with range. After the first partial queue there is
        insufficient time for even one packet at any farther queue. Thus
        exclusive prefix sums of requested durations give the same allocation
        as sequential FIFO iteration, including the final strict deadline.
        """
        eligible = (dist2 < 500**2 - 100**2) & (available > counts)
        _, idx = jax.lax.top_k(j.where(eligible, -dist2, -j.inf), 10)
        old = counts[idx]
        speed = rate(dist2[idx])
        # A packet generated at clock may only start *after* clock. A hovering
        # aircraft must find a queue with an older record to start transfers.
        older = self.stamps[idx, old + 1] < clock
        enabled = (travel > 0) | (j.cumsum(older & eligible[idx]) > 0)
        want = j.where(eligible[idx] & enabled & (speed > 0.05), j.minimum(available[idx] - old, 50), 0)
        durations = want / speed
        starts = travel + j.concatenate((j.zeros(1), j.cumsum(durations)[:-1]))
        count = j.clip(j.ceil((DT - starts) * speed).astype(j.int32) - 1, 0, want)
        new = old + count
        delta = self.stamps[idx, new] - self.stamps[idx, old]
        moment = self.moment[idx, new] - self.moment[idx, old] - old * delta
        reduction = (DT - starts) * delta - moment / speed
        end = j.where(count > 0, clock + starts + (count - 1) / speed, last[idx])
        reward = (delta * self.w[idx]).sum() * 0.001
        return counts.at[idx].set(new), last.at[idx].set(end), idx, reduction, reward, count

    def step(self, s, action, mask):
        ids = j.arange(AGENTS)
        action = j.where(mask[ids, action], action, 0)
        delta = self.move[action]
        p = s.pos + delta
        used = j.minimum(s.energy, self.cost[action])
        travel = j.where(s.energy >= self.cost[action], self.flight[action], DT)
        clock = s.t * DT
        available = self.arrived[s.t]
        dist2 = ((p[:, None] - self.points) ** 2).sum(-1)
        area = (clock - self.stamps[j.arange(self.n), s.done]) * DT + 0.5 * DT**2

        def one(carry, i):
            counts, last, area = carry
            counts, last, idx, reduction, reward, num = self.serve(
                counts, last, dist2[i], available, travel[i], clock
            )
            return (counts, last, area.at[idx].add(-reduction)), (reward, num.sum(), idx, num)

        (counts, last, area), (reward, served, idx, num) = jax.lax.scan(one, (s.done, s.last, area), ids)
        nxt = State(s.t + 1, p, s.energy - used, counts, last, delta)
        bad = (clock + DT - last) > 100 * DT
        reward -= 0.5 * bad.mean()
        return nxt, reward, (area, bad, served, idx, num)

    def summarize(self, end, area, violations):
        """Original a–h metrics plus AoI with the terminal tail included at every PoI."""
        # The reference adds the final triangle only when a queue is nonempty.
        full = (area + 0.5) / (T * DT**2)
        tail = 0.5 * (T * DT - self.stamps[:, -1]) ** 2 / (T * DT**2)
        aoi = full - j.where(end.done == self.arrived[-1], tail, 0.0)
        w = self.w / self.w.mean()
        return {
            "collect": end.done.sum() / self.arrived[-1].sum(),
            "violation": violations.mean() / T,
            "emergency_time": violations.sum(),
            "aoi": aoi.mean(),
            "weighted_aoi": (w * aoi).mean(),
            "weighted_bar": (w * (aoi + violations / T * (480000 / (DT * self.n)))).mean(),
            "full_aoi": full.mean(),
            "visit": (end.done > 0).mean(),
            "energy_ratio": 1 - end.energy.mean() / JOULES,
            "joules": (JOULES - end.energy).sum(),
        }
