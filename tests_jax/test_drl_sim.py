"""The game's equations, per-player optimization, restart and matched reports."""

import csv
import json
from xml.etree import ElementTree

import jax
import jax.numpy as j
import numpy as np
import pytest

from drl_sim import ppo
from drl_sim.game import Game, Scenario, State, relationship
from drl_sim.report import report
from drl_sim.train import VALIDATION_SEED, train
from mcs.train import load


def test_published_social_table_and_er_generation():
    h = relationship(Scenario())
    np.testing.assert_allclose(h[0], [0.11, 0, 0.11, 0.11, 0.11, 0, 0.22, 0.11, 0.22, 0])
    np.testing.assert_allclose(h[9], [0.33, 0, 0.33, 0.33, 0.33, 0, 0.67, 0.33, 0.67, 0])
    assert not h[[1, 2, 3, 6]].any() and h[0, 0] > 0
    assert not relationship(Scenario(graph="er", mu=0)).any()
    np.testing.assert_allclose(relationship(Scenario(users=4, graph="er", mu=1)), 0.75)
    with pytest.raises(ValueError):
        Scenario(users=12)


def test_payoff_revenue_and_battery_clipping_by_hand():
    game = Game(Scenario(users=3))
    s = State(j.array([50.0, 0.7, 0.0]), j.zeros(3))
    nxt, reward, stats = game.step(s, 2, j.array([2, 5, 4]))
    np.testing.assert_allclose(nxt.previous, [0.4, 0.1, 0.0])
    np.testing.assert_allclose(nxt.energy, [48.0, 0.0, 0.0])
    # User zero keeps the fixed table's diagonal term. User one has no outgoing links.
    np.testing.assert_allclose(reward, [16 * 0.8 - 2 + 0.11 * 0.4**2, 16 * 0.2 - 0.7, 0], rtol=1e-6)
    assert stats["completion"] == 1 and stats["server"] == -1
    np.testing.assert_allclose(reward.mean(), stats["extrinsic"] + stats["intrinsic"], atol=1e-6)
    obs = game.observe(nxt, 3)
    np.testing.assert_allclose(obs[0], [0.4, 0.1, 0, 0.5, 0.96, 1.65])
    empty, zero, missed = game.step(nxt, 0, j.array([0, 2, 1]))
    np.testing.assert_array_equal(zero, 0.0)
    np.testing.assert_array_equal(empty.energy, nxt.energy)
    assert missed["completion"] == 0 and missed["server"] == -15


def test_payoff_matches_scalar_loop_through_depletion():
    game = Game()
    rng = np.random.default_rng(452)
    s = game.reset()
    energy = np.full(10, 50.0)
    h, costs = np.array(game.graph), np.array(game.cost, float)
    advance = jax.jit(game.step)
    for _ in range(64):
        a = rng.integers(0, 6, size=10)
        task = int(rng.integers(4))
        x = np.minimum(a * 0.2, energy / costs)
        r = np.zeros(10)
        if x.sum() > 0.001:
            for i in range(10):
                peers = sum(h[i, k] * x[i] * x[k] for k in range(10))
                r[i] = (15 + 0.5 * task) * x[i] / x.sum() - costs[i] * x[i] + peers
            energy -= costs * x
            energy[energy <= 1e-4] = 0
        s, actual, _ = advance(s, task, a)
        np.testing.assert_allclose(s.energy, energy, atol=1e-5)
        np.testing.assert_allclose(actual, r, atol=1e-4)


def test_independent_q_heads_and_behavior_probabilities():
    game = Game(Scenario(users=3, rounds=6))
    actor = ppo.initialize(17, 3)
    key = jax.random.key(93)
    obs, actions, old_logp, value, old_q, reward, _ = ppo.rollout(game, actor, key, "train")
    logits, q = ppo.predict(actor, obs)
    probs = jax.nn.softmax(logits)
    np.testing.assert_allclose(value, (probs * q).sum(-1), atol=1e-6)
    rows, users = np.indices(actions.shape)
    np.testing.assert_allclose(old_logp, j.log(probs[rows, users, actions]), atol=1e-6)
    np.testing.assert_allclose(old_q, q[rows, users, actions], atol=1e-6)
    np.testing.assert_array_equal(reward, ppo.rollout(game, actor, key, "sample")[2])
    changed = jax.tree.map(lambda leaf: leaf.at[1].set(0), actor)
    altered, _ = ppo.predict(changed, obs)
    np.testing.assert_array_equal(altered[:, [0, 2]], logits[:, [0, 2]])
    np.testing.assert_array_equal(altered[:, 1], 0.0)


def test_restart_and_paired_artifacts(tmp_path):
    game = Game(Scenario(users=3, rounds=4))
    cfg = ppo.Training(updates=2, batch=2, validation=4, every=2, epochs=1)
    run = tmp_path / "training"
    train(game, cfg, run, until=1)
    train(game, cfg, run, resume=True)
    expected, update = ppo.build(game, cfg)
    key = jax.random.fold_in(jax.random.key(cfg.seed), 1001)
    for i in (1, 2):
        expected, _ = update(expected, jax.random.fold_in(key, i))
    actual = load(run / "last.npz", expected)
    for x, y in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_allclose(x, y, atol=1e-6)
    out = tmp_path / "eval"
    with pytest.raises(ValueError):
        report(run, out, VALIDATION_SEED, 4)
    report(run, out, 854, 4)
    results = json.loads((out / "summary.json").read_text())
    assert results["methods"]["reply"]["delta"] == 0
    with (out / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 * len(results["methods"])
    ElementTree.parse(out / "results.svg")
    assert "@@DATA@@" not in (out / "replay.html").read_text()


def test_pacing_inputs_use_only_budget_elapsed_time_and_energy():
    game = Game(Scenario(rounds=7))
    params = ppo.initialize(1, game.c.users, 1)
    key = jax.random.key(3)
    obs = ppo.rollout(game, params, key, "train")[0]
    task, state, _, _ = ppo.rollout(game, params, key)
    fraction = 1 - np.arange(7) / 7
    np.testing.assert_allclose(obs[:, 0, -1], fraction, atol=1e-6)
    np.testing.assert_allclose(obs[:, 0, -3], (np.array(game.quality)[task] - 30) / 20, atol=1e-6)
    np.testing.assert_allclose(obs[1:, :, -2], state.energy[:-1] / 50.0 - fraction[1:, None], atol=1e-6)


def test_published_payout_ledger():
    from pathlib import Path

    from mcs.verify import verify

    verify(Path("showcase"))
