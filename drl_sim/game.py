"""A budget-sharing game. Positions and flights do not enter this benchmark."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np


@dataclass(frozen=True)
class Scenario:
    users: int = 10
    rounds: int = 64
    graph: str = "published"
    mu: float = 0.9
    graph_seed: int = 7

    def __post_init__(self):
        if not 1 <= self.users <= 30 or self.rounds < 1:
            raise ValueError("Use between 1 and 30 vehicles and at least one round")
        if not 0 <= self.mu <= 1 or self.graph not in ("published", "er", "none"):
            raise ValueError("Invalid relationship graph")
        if self.graph == "published" and self.users > 10:
            raise ValueError("Use --graph er or none for fleets larger than ten")


def relationship(config):
    """The fixed table factors into degree vectors. Preserve rounding and self terms."""
    n = config.users
    if config.graph == "none":
        return np.zeros((n, n), np.float32)
    if config.graph == "published":
        out_deg = [1, 0, 0, 0, 1, 1, 0, 2, 1, 3]
        in_deg = [1, 0, 1, 1, 1, 0, 2, 1, 2, 0]
    else:
        directed = np.random.default_rng(config.graph_seed).random((n, n)) < config.mu
        np.fill_diagonal(directed, False)
        out_deg, in_deg = directed.sum(1), directed.sum(0)
    expected = np.outer(out_deg, in_deg) / max(1, sum(out_deg))
    return expected[:n, :n].round(2).astype(np.float32)


class State(NamedTuple):
    energy: jax.Array
    previous: jax.Array


class Game:
    def __init__(self, scenario=Scenario()):
        self.c = scenario
        self.cost = j.array(([5, 7, 9, 11, 13] + [5, 6, 7, 8, 9] * 5)[: scenario.users], j.float32)
        self.graph = j.asarray(relationship(scenario))
        self.budget = j.array([15.0, 15.5, 16.0, 16.5])
        self.quality = j.array([10.0, 20.0, 30.0, 40.0])

    def reset(self):
        return State(j.full(self.c.users, 50.0), j.zeros(self.c.users))

    def draw(self, key):
        task_key, noise_key = jax.random.split(key)
        uniform = jax.random.uniform(task_key, (self.c.rounds, 1))
        tasks = (uniform >= j.array([0.1, 0.3, 0.6])).sum(-1)
        noise = jax.random.gumbel(noise_key, (self.c.rounds, self.c.users, 6))
        return tasks, noise

    def observe(self, state, task):
        previous = j.broadcast_to(state.previous, self.graph.shape)
        money = j.full_like(self.cost, self.budget[task] / 10)
        return j.column_stack((previous, self.cost / 10, state.energy / 50, money))

    def step(self, state, task, action):
        effort = j.minimum(0.2 * action, state.energy / self.cost)
        total = effort.sum()
        completed = total > 0.001
        payment = self.budget[task] * effort / j.maximum(0.001, total)
        spending = effort * self.cost
        external = j.where(completed, payment - spending, 0.0)
        social = j.where(completed, effort * (self.graph @ effort), 0.0)
        remaining = state.energy - j.where(completed, spending, 0.0)
        nxt = State(j.where(remaining <= 1e-4, 0.0, remaining), effort)
        # The publisher pays the posted budget even on an empty round.
        stats = {
            "server": self.quality[task] * total - self.budget[task],
            "extrinsic": external.mean(),
            "intrinsic": social.mean(),
            "effort": total,
            "per_budget": total / self.budget[task],
            "completion": completed.astype(j.float32),
        }
        return nxt, external + social, stats

    def best_reply(self, state, task):
        """Each player myopically maximizes own utility against last round's peers."""
        candidates = j.minimum(j.arange(6) * 0.2, (state.energy / self.cost)[:, None])
        old = state.previous
        others = j.maximum(old.sum() - old, 0.0)
        total = others[:, None] + candidates
        payout = self.budget[task] * candidates / j.maximum(0.001, total)
        peer = (self.graph @ old)[:, None] + j.diag(self.graph)[:, None] * (candidates - old[:, None])
        utility = payout + candidates * (peer - self.cost[:, None])
        return j.argmax(j.where(total > 0.001, utility, 0.0), axis=-1)
