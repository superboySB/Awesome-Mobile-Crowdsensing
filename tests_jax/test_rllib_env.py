import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("ray", reason="Run in the optional mcs-jax:rllib image")
from ray.rllib.utils.pre_checks.env import check_multiagent_environments

from mcs.rllib_env import RLlibCrowdSim, _grid


def test_rllib_checks_and_full_rollout():
    env = RLlibCrowdSim({"road": True})
    check_multiagent_environments(env)
    obs, info = env.reset(seed=42)
    rng = np.random.default_rng(42)
    assert set(obs) == set(info) == {"cars_0", "cars_1", "drones_0", "drones_1"}
    for step in range(120):
        actions = {aid: rng.choice(np.flatnonzero(o["action_mask"])) for aid, o in obs.items()}
        obs, rewards, terminated, truncated, infos = env.step(actions)
        assert all(env.get_observation_space(aid).contains(o) for aid, o in obs.items())
        assert len(set(rewards.values())) == 1
        assert all("aoi" in row for row in infos.values())
        assert terminated["__all__"] == (step == 119)
        assert not any(truncated.values())
    with pytest.raises(RuntimeError, match="reset"):
        env.step(actions)


def test_local_reward_matches_world_with_reordered_actions():
    env = RLlibCrowdSim({"city": "sf", "drones": 1, "cars": 1, "interval": 0, "reward": "local"})
    obs, _ = env.reset(seed=123)
    first = obs["cars_0"]["vector"].copy()
    actions = [np.flatnonzero(obs[k]["action_mask"])[-1] for k in env.agents]
    expected, _, local, *_ = env._advance(env.state, jnp.asarray(actions))
    _, rewards, *_ = env.step({"cars_0": actions[1], "drones_0": actions[0]})
    assert [rewards[aid] for aid in env.agents] == pytest.approx(np.asarray(local))
    np.testing.assert_array_equal(env.state.pos, expected.pos)
    obs, _ = env.reset(seed=123)
    np.testing.assert_array_equal(first, obs["cars_0"]["vector"])
    with pytest.raises(ValueError, match="every vehicle"):
        env.step({"cars_0": 0})


def test_no_future_emergency_data_in_any_observation():
    env = RLlibCrowdSim({"horizon": 4, "interval": 2, "drones": 1, "cars": 0})
    obs, _ = env.reset(seed=42)
    env.state = env.state._replace(events=env.state.events.at[0].set(jnp.array([50.0, 90.0])))
    replaced = env._observations()
    for field in obs["drones_0"]:
        np.testing.assert_array_equal(obs["drones_0"][field], replaced["drones_0"][field])
    for _ in range(2):
        obs, *_ = env.step({"drones_0": 0})
    np.testing.assert_allclose(
        obs["drones_0"]["state"][-4:-2], jnp.array([50.0, 90.0]) / env.world.map.extent
    )


def test_grid_averages_overlaps_and_rejects_out_of_bounds():
    xy = jnp.array([[0.2, 0.4], [0.21, 0.42], [-0.01, 0], [1.0, 1.0]])
    grid = np.asarray(_grid(xy, jnp.array([0.2, 0.6, 0.9, 0.3])))
    assert grid[2, 4] == pytest.approx(0.4)
    assert grid[9, 9] == pytest.approx(0.3)
    assert np.count_nonzero(grid) == 2
