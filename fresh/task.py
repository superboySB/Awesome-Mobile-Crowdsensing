"""RealAoI-v0 on a 40x40 action lattice, in grid units and seconds."""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

WALLS = (
    (0, 3, 1, 1),
    (2, 9, 2, 1),
    (1, 3, 1, 2),
    (2, 15, 2, 1),
    (2, 0, 1, 1),
    (4, 4, 1, 1),
    (5, 4, 1, 3),
    (5, 11, 1, 3),
    (10, 0, 3, 1),
    (10, 1, 1, 1),
    (10, 5, 1, 3),
    (8, 10, 3, 1),
    (9, 15, 1, 1),
    (13, 6, 1, 2),
    (13, 13, 1, 2),
    (12, 15, 4, 1),
    (15, 10, 1, 1),
)
POI = np.loadtxt(Path(__file__).with_name("poi.csv"), delimiter=",") * 16
H = 250
ACTIONS = np.stack(np.indices((11, 11)), -1).reshape(-1, 2) - 5
STATES = np.stack(np.indices((40, 40)), -1).reshape(-1, 2)
CENTER = 820


class Table(NamedTuple):
    end: jax.Array
    valid: jax.Array
    nearest: jax.Array
    capacity: jax.Array
    energy: jax.Array
    xy: jax.Array
    nodes: jax.Array
    context: jax.Array


def feasible():
    """Exactly sample 101 points on each segment using rational lattice units."""
    blocked = np.zeros((16, 16), bool)
    for x, y, w, h in WALLS:
        blocked[x : x + w, y : y + h] = True
    p = STATES[:, None] + ACTIONS
    valid = ((p >= 0) & (p < 40)).all(2)
    for t in range(101):
        cell = ((STATES[:, None] * 100 + ACTIONS * t) // 250).clip(0, 15)
        valid &= ~blocked[cell[..., 0], cell[..., 1]]
    dest = np.where(valid, p @ [40, 1], np.arange(len(p))[:, None])
    return dest.astype(np.int32), valid


def power(flight, k):
    v = 25.0
    q = v * v / (2 * 4.03**2)
    cruise = (
        79.8563 * (1 + 3 * (v / 120) ** 2)
        + 88.6279 * np.sqrt(np.sqrt(1 + q * q) - q)
        + 0.5 * 0.6 * 1.225 * 0.05 * 0.503 * v**3
    )
    return (cruise * flight + (79.8563 + 88.6279 + 0.01 * k) * (20 - flight)) * 0.001


def build(antennas=10, packet=5.0, count=256):
    """Precompute the ZF/MRC decision for each reachable endpoint and hover time."""
    if not 2 <= antennas <= min(count + 1, 33) or packet <= 0 or not 1 <= count <= len(POI):
        raise ValueError("Check antenna, packet and sensor counts")
    pos = 0.4 * STATES
    valid_end, valid = feasible()
    delta = pos[:, None] - POI[:count]
    dist2 = (delta**2).sum(-1)
    nearest = np.argsort(dist2)[:, : antennas - 1]
    d = np.take_along_axis(dist2, nearest, axis=1)
    snr1 = 1e-8 / (d * 1e4 + 130**2) / 10 ** (-13.4)
    flight = np.where(valid, np.linalg.norm(ACTIONS, axis=1) * 1.6, 20.0)
    # K feasible iff the Kth closest upload fits. If a larger K serves
    # fewer users, that smaller set already fits at its own (better) SNR.
    k = np.arange(1, antennas)
    rate = 0.1 * np.log2(1 + snr1 * np.where(k == 1, antennas, antennas - k))
    capacity = np.where(rate[valid_end] * (20 - flight[..., None]) >= packet, k, 0).max(-1)
    ctx = np.exp(-dist2 / 10)
    return Table(
        *map(
            j.asarray,
            (
                valid_end,
                valid,
                nearest.astype(np.int32),
                capacity.astype(np.int32),
                power(flight, capacity).astype(np.float32),
                pos.astype(np.float32),
                POI[:count].astype(np.float32),
                ctx.astype(np.float32),
            ),
        )
    )


def step(tab, pos, age, action):
    loc = tab.end[pos, action]
    k = tab.capacity[pos, action]
    ids = tab.nearest[loc]
    active = j.arange(ids.shape[-1]) < k[:, None]
    hits = j.zeros((len(loc), len(age)), bool).at[j.arange(len(loc))[:, None], ids].set(active)
    after = j.where(hits.any(0), 1.0, age + 1)
    spent = tab.energy[pos, action]
    return (loc, after), (age.mean() - after.mean(), spent, hits, ~tab.valid[pos, action])


def features(tab, pos, age):
    """Global age field projected onto legal commands for each UAV."""
    end = tab.end[pos]
    k = tab.capacity[pos]
    idx = tab.nearest[end]
    fresh = age[idx] * (j.arange(idx.shape[-1]) < k[..., None])
    context = tab.context @ age / 1000
    sep = j.sqrt(((tab.xy[end][:, :, None] - tab.xy[pos]) ** 2).sum(-1) + 0.001)
    sep = j.where(j.eye(len(pos), dtype=bool)[:, None], 32.0, sep).min(-1)
    peer = j.minimum(1.0, sep / 4)
    gain = j.log1p(fresh.sum(-1) / 60.0)
    a = j.stack(
        (
            gain,
            fresh.max(-1) / 60.0,
            k / 10.0,
            context[end],
            peer,
            tab.energy[pos] / 5,
            tab.xy[end][..., 0] / 16.0,
            tab.xy[end][..., 1] / 16.0,
        ),
        -1,
    )
    return a, tab.valid[pos]
