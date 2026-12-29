"""Pure transitions on upstream grid coordinates, with 15-second time steps."""

import itertools
import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from .data import SITES

GAMMA = 0.95
BATTERY = 359640
DT = 15


def power(speed):
    v = speed
    u = v**2 / (2 * 4.03**2)
    return (
        79.8563 * (1 + 3 * v**2 / 120**2)
        + 88.6279 * math.sqrt(math.sqrt(1 + u * u) - u)
        + 0.5 * 0.6 * 1.225 * 0.05 * 0.503 * v**3
    )


class State(NamedTuple):
    pos: jax.Array
    energy: jax.Array
    people: jax.Array
    velocity: jax.Array
    age: jax.Array


@dataclass(frozen=True)
class Scenario:
    campus: str = "purdue"
    drones: int = 2
    mcl: int = 117


class World:
    def __init__(self, c=Scenario()):
        if c.drones not in (1, 2, 3):
            raise ValueError("Exact joint actions support 1, 2 or 3 UAVs")
        self.c = c
        self.site = site = SITES[c.campus]
        self.extent = j.array(site.extent, j.float32)
        self.radius = site.radius(c.mcl)
        stride = site.stride
        d = int(0.7 * stride)
        single = [
            (0, 0),
            (stride, 0),
            (-stride, 0),
            (0, stride),
            (0, -stride),
            (d, d),
            (d, -d),
            (-d, d),
            (-d, -d),
        ]
        moves = np.array(list(itertools.product(single, repeat=c.drones)), np.float32)
        self.moves = j.array(moves)
        self.cost = j.array(np.where((moves != 0).any(-1), power(18), power(0)) * DT, j.float32)

    def reset(self, people, key, jitter):
        pos = self.extent * 0.5 + self.site.stride * jitter * jax.random.uniform(
            key, (self.c.drones, 2), minval=-1, maxval=1
        )
        return State(
            pos,
            j.full((self.c.drones,), BATTERY, j.float32),
            people,
            j.zeros_like(people),
            j.ones(len(people)),
        )

    def step(self, s, action, people):
        """Advance all aircraft, then check the union of coverage once per person."""
        cost = self.cost[action]
        pos = s.pos + self.moves[action]
        dist_sq = j.square(pos[:, None] - people).sum(-1)
        covered = (dist_sq <= self.radius**2).any(0)
        age = j.where(covered, 1.0, s.age + 1)
        nxt = State(pos, s.energy - cost, people, people - s.people, age)
        reward = (s.age - age).mean() - 3 * cost.sum() / BATTERY
        info = {
            "aoi": age.mean(),
            "energy": cost.mean() / BATTERY,
            "coverage": covered.mean(),
            "collection": (s.age * covered).mean(),
        }
        return nxt, reward, info
