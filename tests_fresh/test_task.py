import jax
import jax.numpy as j
import numpy as np
import pytest

from fresh import iqn, task


@pytest.fixture(scope="module")
def table():
    return task.build()


def test_power_and_collision(table):
    # Command (+2,-2) from (8,8) runs into x=10,y=6.
    pos = j.array([task.CENTER])
    (loc, age), (_, spent, hit, blocked) = task.step(table, pos, j.ones(256), j.array([110]))
    assert int(loc[0]) == task.CENTER and blocked[0] and not hit.any()
    assert (age == 2).all()
    assert spent[0] == pytest.approx(task.power(20.0, 0))
    assert task.power(0.0, 0) == pytest.approx(3.369684)


def test_duplicate_transmissions_and_hover(table):
    pos = j.full(2, task.CENTER)
    (_, age), (r, spent, hits, blocked) = task.step(table, pos, j.ones(256), j.array([60, 60]))
    assert hits[0].sum() == 9 and hits[1].sum() == 9
    assert not blocked.any()
    assert r == pytest.approx(-1 + 9 / 256)
    assert (age == 1).sum() == 9
    assert float(spent.mean()) == pytest.approx(task.power(0.0, 9))


def test_against_original_nested_k_selection(table):
    # Independent, literal search over all multiplexing levels and every upload.
    pairs = np.argwhere(table.valid)[::751]
    for pos, cmd in pairs:
        end = int(table.end[pos, cmd])
        dis = np.linalg.norm(task.POI - task.STATES[end] * 0.4, axis=1) * 100
        hover = 20 - np.linalg.norm(task.ACTIONS[cmd]) * 1.6
        success = []
        for k in range(10):
            snr = (10 - k if k >= 2 else 10) * 1e-8 / (np.sort(dis)[:k] ** 2 + 130**2) / 10 ** (-13.4)
            success.append(int((0.1 * np.log2(1 + snr) * hover >= 5).sum()))
        assert int(table.capacity[pos, cmd]) == success.index(max(success))


def test_dueling_quantiles_greedy_order():
    net = iqn.init(31)
    z = jax.random.normal(jax.random.key(5), (2, 4, 2, 121, 16))
    tau = j.broadcast_to((j.arange(64) + 0.5) / 64, (2, 4, 64))
    full = iqn.quantiles(net, z, tau).mean(-1)
    np.testing.assert_array_equal(full.argmax(-1), iqn.q_mean(net, z).argmax(-1))


def test_nonzero_recurrent_update(table):
    state, step = iqn.learner(table, 31, actors=2, minibatch=2, repeats=2, size=64)
    prior = np.asarray(state[0]["memory"]).copy()
    state, (metrics, loss) = step(state, jax.random.key(7))
    assert np.isfinite(metrics).all() and loss > 0
    assert (prior != state[0]["memory"]).any()
