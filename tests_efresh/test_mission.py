import jax
import jax.numpy as j
import numpy as np
import pytest

from efresh import mission as m
from efresh import ppo


def test_backhaul_and_shared_capacity():
    data = j.zeros(256).at[0].set(30)
    tx = m.transfer(data, m.POS[0], 10.0, 5.0, False)
    expected = 0.4 * 5 / 1.001
    assert float(tx[0][0]) == pytest.approx(expected)
    dist = np.linalg.norm(np.asarray(m.POS[0]) - 500)
    snr = 86.0 - 20 * np.log10(4 * np.pi * dist / 0.125 + 0.001)
    assert float(tx[2]) == pytest.approx(expected / np.log2(1 + 10 ** (snr / 10)), rel=1e-5)
    assert m.transfer(data, m.POS[0], 10.0, 50.0, False)[0].sum() == 0


def test_energy_and_sequential_conservation():
    s = m.reset(jax.random.key(1), 2, False)
    s = s._replace(pos=j.tile(m.POS[0], (2, 1)))
    after, _, (sent, latency, energy, blocked) = m.step(s, j.array([[0.0, 0.0, 0.5]] * 2))
    assert not blocked.any() and (latency <= 60.001).all()
    np.testing.assert_allclose(s.bits - after.bits, sent.sum(0), atol=4e-6)
    np.testing.assert_allclose(s.energy - after.energy, energy, atol=0.02)
    assert (after.bits >= 0).all()


def test_wall_and_fairness():
    s = m.reset(jax.random.key(5), 1, False)
    assert m.fairness(s) == 0
    assert m.fairness(s._replace(bits=s.bits * 0.25)) == pytest.approx(1.0)
    after, _, (_, _, energy, blocked) = m.step(s, j.array([[16.0, 0.0, 0.0]]))
    assert blocked[0] and energy[0] > 0
    np.testing.assert_array_equal(after.pos, s.pos)


def test_recurrent_updates():
    state, update = ppo.build(31, 2, 4, 2, True)
    result, metrics, loss = update(state, jax.random.key(3))
    assert np.isfinite(metrics).all() and np.isfinite(loss)
    assert not np.allclose(state[0][0], result[0][0])
