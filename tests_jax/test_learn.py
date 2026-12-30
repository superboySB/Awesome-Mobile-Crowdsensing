"""Check training semantics independently of the long-run benchmark scores."""

import jax
import jax.numpy as j
import numpy as np
import pytest

from mcs import episode, learn, policy
from mcs.world import Config, World


@pytest.fixture(scope="module")
def world():
    return World(Config(drones=1, cars=1, limit=32, horizon=6, interval=2))


def test_gae_advances_time_axis_and_zeros_terminal_bootstrap():
    rewards = j.array([[2.0, 1.0], [0.0, 0.0], [5.0, 0.0]])
    values = j.array([[1.0, 0.0], [3.0, 0.0], [2.0, 0.0]])
    # First trajectory's residuals are [2.5, -2, 3]. Recursion factor = 1/4.
    adv = learn.gae(rewards, values, gamma=0.5, lam=0.5)
    np.testing.assert_array_equal(adv, [[2.1875, 1.0], [-1.25, 0.0], [3.0, 0.0]])
    ret = values + learn.gae(rewards, values, gamma=1.0, lam=1.0)
    np.testing.assert_array_equal(ret, [[7.0, 1.0], [5.0, 0.0], [5.0, 0.0]])


def test_hard_and_surrogate_forward_agree_and_actions_have_gradients(world):
    s = world.reset(jax.random.key(7))
    action = j.array([1, 3])
    logits = j.zeros((2, 9))
    hard = world.advance(s, action)
    surrogate = world.advance(s, action, probs=jax.nn.softmax(logits))
    for exact, relaxed in zip(jax.tree.leaves(hard), jax.tree.leaves(surrogate), strict=True):
        np.testing.assert_array_equal(exact, relaxed)

    def x_position(z):
        end = world.advance(s, action, probs=jax.nn.softmax(z))[0]
        return end.pos[0, 0]

    gradient = jax.grad(x_position)(logits)
    # With uniform probabilities, the east/west derivatives are +/- 270 / 9.
    np.testing.assert_allclose(gradient[0, 1:3], [30.0, -30.0], atol=1e-4)
    np.testing.assert_array_equal(gradient[1], 0.0)


def test_batched_evaluation_matches_individual_episode_and_trace(world):
    actor = policy.actor(17)
    keys = episode.paired_keys(456, 3)
    np.testing.assert_array_equal(
        jax.random.key_data(keys[:1]), jax.random.key_data(episode.paired_keys(456, 1))
    )
    evaluate = episode.evaluate(world)
    batched = jax.jit(jax.vmap(evaluate, (None, 0)))(actor, keys)
    single = jax.jit(episode.evaluate(world, trace=True))
    for i, key in enumerate(keys):
        stats, (start, steps, (states, actions, links, relay)) = single(actor, key)
        for name, value in stats.items():
            np.testing.assert_allclose(batched[name][i], value, rtol=1e-5, atol=1e-5)
        assert actions.shape == (world.c.horizon, world.c.agents)
        assert not (links.sum(axis=1) > 1).any()
        assert relay.shape == (world.c.horizon, world.c.drones, world.c.cars)
        # Fused and separate GPU reductions may differ by one float32 ULP.
        np.testing.assert_allclose(stats["energy"], steps["energy"].sum(), rtol=5e-7)
        np.testing.assert_allclose(stats["aoi"], states.age.mean())
        np.testing.assert_allclose(stats["delay"], states.wait[-1].mean())
        np.testing.assert_allclose(stats["response"], states.served[-1].mean())
        np.testing.assert_allclose(
            stats["energy"], (start.energy - states.energy[-1]).sum() / 1000, atol=1e-3
        )


def _update(world, algo, window=4):
    cfg = learn.Train(algo=algo, updates=2, batch=4, epochs=2, minibatches=2, window=window)
    initial, update = learn.build(world, cfg)
    updated, stats = update(initial, jax.random.key(102))
    assert stats["gradient"] > 0
    for item in jax.tree.leaves((updated, stats)):
        assert np.isfinite(item).all()
    assert any(
        not np.array_equal(left, right)
        for left, right in zip(jax.tree.leaves(initial[0]), jax.tree.leaves(updated[0]), strict=True)
    )
    return stats


@pytest.mark.parametrize("algo", ["mappo", "ippo"])
def test_policy_update_compares_against_frozen_rollout_probabilities(world, algo):
    stats = _update(world, algo)
    # The old implementation detached the current logp, making all ratios one.
    assert stats["kl"] > 0 and stats["entropy"] > 0 and stats["critic"] > 0


def test_mabptt_truncation_changes_gradient_but_not_forward_return(world):
    short = _update(world, "mabptt", window=1)
    full = _update(world, "mabptt", window=world.c.horizon)
    np.testing.assert_allclose(short["reward"], full["reward"], atol=1e-6)
    assert not np.isclose(short["gradient"], full["gradient"])


def test_team_score_estimator_excludes_self_and_detaches_returns():
    r = j.array([[1.0, 4.0], [3.0, 2.0]])
    lp = j.array([[-1.0, -2.0], [-3.0, -4.0]])
    assert learn.score_correction(r, lp) == 0
    dr, dp = jax.grad(learn.score_correction, argnums=(0, 1))(r, lp)
    np.testing.assert_array_equal(dr, 0)
    np.testing.assert_allclose(dp, [[-0.03, 0.5], [0.03, -0.5]], atol=1e-6)
    with pytest.raises(ValueError):
        learn.Train(algo="mabptt", team_pg=1, batch=1)


def test_team_score_changes_gradient_on_scheduled_links():
    world = World(Config(horizon=5, interval=2, limit=12, road=True, radio="scheduled"))

    def run(weight):
        init, step = learn.mabptt(world, learn.Train(algo="mabptt", batch=4, team_pg=weight))
        return step(init, jax.random.key(12))[1]

    pure, mixed = run(0.0), run(2.0)
    np.testing.assert_allclose(pure["reward"], mixed["reward"], atol=1e-5)
    assert np.isfinite(mixed["gradient"]) and not np.isclose(pure["gradient"], mixed["gradient"])


def test_a2c_consumes_each_on_policy_batch_once(world):
    cfg = learn.Train(algo="a2c", epochs=3, minibatches=7, batch=3, updates=2)
    assert (cfg.epochs, cfg.minibatches) == (1, 1)
    stats = _update(world, "a2c")
    assert stats["entropy"] > 0 and stats["critic"] > 0 and stats["kl"] == 0
