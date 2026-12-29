import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import pytest

from mcs.divert.policy import FRAME, WIDTH, episode, make_actor, stack
from mcs.divert.world import legal, metrics, reset, scene, step


def test_original_charger_trajectory():
    s, points = reset(), j.asarray(scene())
    for row in json.loads(Path(__file__).with_name("divert_source.json").read_text()):
        s, reward = step(s, points, j.asarray(row["action"]))
        np.testing.assert_allclose(s.pos, row["pos"], atol=1e-6)
        np.testing.assert_allclose(s.stock, row["stock"], atol=.013)
        np.testing.assert_allclose(reward, row["reward"], atol=.0001)
        np.testing.assert_allclose(s.energy, row["energy"], atol=.001)
        np.testing.assert_array_equal(s.collisions, row["collisions"])
        assert s.visits.sum() == row["visits"]


def test_station_contention_capacity_and_exclusion():
    current = reset()
    current = current._replace(energy=j.array([20., 19.]), stock=current.stock.at[2].set(13.))
    points = j.asarray(scene())
    s, _ = step(current, points, j.zeros((2, 2)))
    np.testing.assert_allclose(s.energy, [30., 22.])
    assert s.stock[2] == 0
    s, _ = step(s, points, j.zeros((2, 2)))
    assert s.stock[2] == 0
    assert (s.remaining == 5.).all()
    assert s.charged.sum() == 13.


def test_partial_and_full_payments():
    points = j.asarray(scene()).at[:, :2].set(5.)
    s = reset()._replace(pos=j.full((2, 2), 5.), energy=j.array([.05, .1]))
    s, _ = step(s, points, j.zeros((2, 2)))
    assert s.energy.sum() == 0
    assert float(metrics(s, points)["energy"]) == pytest.approx(.15, abs=1e-5)
    s = reset()._replace(pos=j.full((2, 2), 5.))
    points = points.at[:, 2].set(.12251)
    for _ in range(3):
        s, _ = jax.jit(step)(s, points, j.zeros((2, 2)))
    # Full payments leave exactly zero, even with approximate GPU division.
    assert (s.remaining == 0).all()


def test_three_step_window_resets_without_leakage():
    history = j.ones((2, WIDTH))
    current = j.full((2, FRAME), 3.)
    assert (stack(history, current, True, 1) == 3).all()
    assert (stack(history, current, False, 0) == 3).all()
    sequence = stack(history, current, False, 1)
    assert (sequence[:, :FRAME] == 3).all()
    assert (sequence[:, FRAME:] == 1).all()


def test_complete_episode_balances_energy_and_stock():
    points = j.asarray(scene())
    assert points[72, 0] == 16
    assert legal(points[:, 3:]).all()
    row, history = episode(points, make_actor(23), jax.random.key(0), tape=True)
    assert history.stock.shape == (500, 5)
    assert (history.energy >= 0).all() and (history.energy <= 50.00001).all()
    assert (history.stock >= 0).all()
    assert (history.remaining >= 0).all()
    assert row["charged"] == pytest.approx(float(250 - history.stock[-1].sum()), abs=.0005)
    assert row["energy"] == pytest.approx(float(100 + row["charged"] - history.energy[-1].sum()), abs=.001)
    assert row["collection"] > .9
