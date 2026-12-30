"""Optional RLlib adapter. The JAX training loop does not import Ray."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from . import policy
from .world import Config, World


def _grid(unit_xy, age):
    """Mean scaled AoI, indexed [east, north]. Empty cells are zero."""
    inside = ((unit_xy >= 0) & (unit_xy <= 1)).all(axis=1)
    xy = jnp.clip(jnp.floor(unit_xy * 10).astype(jnp.int32), 0, 9)
    index = 10 * xy[:, 0] + xy[:, 1]
    count = jnp.bincount(index, weights=inside.astype(jnp.float32), length=100)
    total = jnp.bincount(index, weights=age * inside, length=100)
    return (total / jnp.maximum(count, 1)).reshape(10, 10)


def _observe(world, s):
    """Current beacons and pending calls, without future release coordinates."""
    c, m = world.c, world.map
    options = world.options(s)
    features = policy.observe(world, s, options).reshape(c.agents, -1)
    vehicles = jnp.column_stack(
        (
            s.pos / m.extent,
            jnp.clip(s.velocity / world.speed[:, None], -1.0, 1.0),
            s.energy / c.battery,
            world.air,
        )
    )
    time = s.t / c.horizon
    vector = jnp.column_stack((vehicles, jnp.full(c.agents, time), features))
    xy = m.xy[s.t]
    age = s.age / (c.horizon + 1)
    local = 0.5 + (xy - s.pos[:, None]) / (4 * world.radius[:, None, None])
    grids = jax.vmap(_grid, (0, None))(local, age)
    calls = jnp.column_stack((s.events / m.extent, (s.wait + 1) / (c.horizon + 1)))
    calls = jnp.where(world.pending(s)[:, None] > 0, calls, 0.0)
    state = jnp.concatenate(
        (vehicles.ravel(), _grid(xy / m.extent, age).ravel(), calls.ravel(), jnp.array([time]))
    )
    return vector, grids, state, policy.control_mask(world, s, options).astype(jnp.float32)


class RLlibCrowdSim(MultiAgentEnv):
    """One synchronous air-ground world with a separate space per agent."""

    def __init__(self, env_config=None):
        super().__init__()
        cfg = dict(env_config or {})
        self.reward_mode = cfg.pop("reward", "team")
        if self.reward_mode not in ("team", "local"):
            raise ValueError("reward must be 'team' or 'local'")
        c = Config(**cfg)
        self.world = World(c)
        self.possible_agents = [f"drones_{i}" for i in range(c.drones)] + [
            f"cars_{i}" for i in range(c.cars)
        ]
        self.agents = self.possible_agents.copy()
        self._agent_ids = set(self.agents)
        self.action_spaces = {aid: spaces.Discrete(9) for aid in self.agents}
        obs_space = spaces.Dict(
            {
                "vector": spaces.Box(-np.inf, np.inf, (7 + 9 * policy.WIDTH,), np.float32),
                "grid": spaces.Box(0.0, 1.0, (10, 10), np.float32),
                "state": spaces.Box(-1.0, 1.0, (6 * c.agents + 100 + 3 * self.world.e + 1,), np.float32),
                "action_mask": spaces.Box(0.0, 1.0, (9,), np.float32),
            }
        )
        self.observation_spaces = dict.fromkeys(self.agents, obs_space)
        self._reset = jax.jit(self.world.reset)
        self._advance = jax.jit(self.world.advance)
        self._observe = jax.jit(lambda s: _observe(self.world, s))
        self._done = True

    def _observations(self):
        vec, grid, state, mask = jax.device_get(self._observe(self.state))
        return {
            aid: {"vector": vec[i], "grid": grid[i], "state": state, "action_mask": mask[i]}
            for i, aid in enumerate(self.agents)
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        if seed is None:
            seed = int(self.np_random.integers(2**32))
        self.state = self._reset(jax.random.key(seed))
        self._done = False
        return self._observations(), {aid: {} for aid in self.agents}

    def step(self, action_dict):
        if self._done:
            raise RuntimeError("Call reset() before stepping a new episode")
        if action_dict.keys() != self._agent_ids:
            raise ValueError("Provide one action for every vehicle")
        if any(not self.action_spaces[aid].contains(act) for aid, act in action_dict.items()):
            raise ValueError("Expected actions in Discrete(9)")
        # RLlib may supply keys in any order. World always stores UAVs first.
        actions = np.array([action_dict[aid] for aid in self.agents], dtype=np.int32)
        self.state, team, local, stats, _, _ = self._advance(self.state, actions)
        team, local, stats, t = jax.device_get((team, local, stats, self.state.t))
        rewards = {
            aid: float(team if self.reward_mode == "team" else local[i])
            for i, aid in enumerate(self.agents)
        }
        self._done = bool(t >= self.world.c.horizon)
        keys = [*self.agents, "__all__"]
        terminated = dict.fromkeys(keys, self._done)
        truncated = dict.fromkeys(keys, False)
        metrics = {key: float(value) for key, value in stats.items()}
        infos = {aid: metrics.copy() for aid in self.agents}
        return self._observations(), rewards, terminated, truncated, infos


def main():
    """Run RLlib's official environment check and one complete legal-action rollout."""
    from ray.rllib.utils.pre_checks.env import check_multiagent_environments

    env = RLlibCrowdSim({"road": True})
    check_multiagent_environments(env)
    rng = np.random.default_rng(42)
    obs, _ = env.reset(seed=42)
    total_reward, aoi, replies = 0.0, 0.0, 0
    for step in range(1, env.world.c.horizon + 1):
        actions = {aid: rng.choice(np.flatnonzero(row["action_mask"])) for aid, row in obs.items()}
        obs, rewards, terminated, truncated, infos = env.step(actions)
        first = env.agents[0]
        total_reward += rewards[first]
        aoi += infos[first]["aoi"]
        replies += int(infos[first]["replies"])
        if terminated["__all__"] or truncated["__all__"]:
            break
    print(
        json.dumps(
            {"steps": step, "team_return": total_reward, "mean_aoi": aoi / step, "replies": replies}
        )
    )
    env.close()


if __name__ == "__main__":
    main()
