from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import pytest

from indoor import model, vime
from indoor.data import SHAFTS, counts
from indoor.env import A, P, T, World
from indoor.train import update_dual


@pytest.fixture(scope="module")
def w():
    return World()


def test_layout_and_lifts(w):
    assert w.dest.shape == (1041, 28)
    np.testing.assert_array_equal(np.bincount(w.nodes[:, 0]), [487, 554])
    np.testing.assert_array_equal(np.bincount(w.poi[:, 0], weights=w.init), [14058, 4286])
    assert w.n == 390 and int(w.dist[w.start].max()) == 26
    assert np.sum(w.valid[:, 27]) == 28
    assert np.all(w.valid[:, 12])
    s = w.reset(jax.random.key(0))
    assert w.observe(s).shape == (5, 411)
    assert (w.observe(s)[:, 198:390] == 0).all()
    nodes = np.asarray(w.nodes)
    for z in range(2):
        for k, shaft in enumerate(SHAFTS[z]):
            loc = int(np.flatnonzero((nodes == (z, *shaft)).all(1))[0])
            assert w.valid[loc, 26 - z] and not w.valid[loc, 25 + z]
            reached = w.dest[loc, 26 - z]
            np.testing.assert_array_equal(nodes[reached], [1 - z, *SHAFTS[1 - z, k]])


def test_unsafe_payloads_are_not_accepted(tmp_path: Path):
    file = tmp_path / "unexpected.pkl"
    file.write_bytes(b"cbuiltins\nlist\n.")
    with pytest.raises(ValueError, match="literal binary"):
        counts(file, 1)


def test_priority_and_refresh(w):
    valid = np.asarray(w.valid)
    serve = np.asarray(w.service)
    assert np.all(serve[:, [2, 7, 10, 11, 12, 13, 14, 17, 22]] == w.n)
    loc, a = np.argwhere((serve[:, :, 0] < w.n) & valid)[0]
    s = w.reset(jax.random.key(99))._replace(t=j.array(P - 1), node=j.full(A, int(loc)))
    nxt, (dc, _, _, _) = w.step(s, j.full(A, int(a)))
    assert dc[0] > 0 and dc.sum() <= s.initial.sum()
    assert nxt.visits[0].sum() > 0 and nxt.visits[1].sum() == 0
    np.testing.assert_array_equal(nxt.remaining, w.init)
    assert nxt.t == P
    where = int(np.flatnonzero(valid[:, 26])[0])
    s = nxt._replace(node=j.full(A, where))
    nxt, (_, bonus, _, _) = w.step(s, j.full(A, 26))
    assert nxt.rides == 5
    np.testing.assert_array_equal(bonus[1:], -40.0)
    assert nxt.lock.sum() == 1


def test_numpy_reference_across_both_periods(w):
    """Independent legal move walk with the original nested sampling loop."""
    nodes = [tuple(map(int, n)) for n in np.asarray(w.nodes)]
    poi = {tuple(map(int, p)): i for i, p in enumerate(np.asarray(w.poi))}
    valid = np.asarray(w.valid)
    destinations = np.asarray(w.dest)
    rng = np.random.default_rng(337)
    s = w.reset(jax.random.key(0))
    demand = np.asarray(s.initial).copy()
    visits = np.zeros((2, w.n), int)
    collected = np.zeros(2)
    loc = [int(w.start)] * A
    actions = []
    for step in range(T):
        if step == P:
            demand = np.asarray(w.init).copy()
        row = []
        for user, node in enumerate(loc):
            a = int(rng.choice(np.where(valid[node])[0]))
            row.append(a)
            z, x, y = nodes[node]
            if a >= 25:
                cells = [nodes[node]]
            else:
                dx, dy = divmod(a, 5)
                dx -= 2
                dy -= 2
                cells = [
                    (z, x + 10 * i * np.sign(dx), y + 10 * k * np.sign(dy))
                    for i in range(abs(dx))
                    for k in range(i, abs(dy))
                ]
            capacity = 175
            for cell in cells:
                if cell not in poi:
                    continue
                p = poi[cell]
                take = min(capacity, demand[p])
                demand[p] -= take
                capacity -= take
                visits[step // P, p] += 1
                collected[step // P] += take
                if capacity == 0:
                    break
            loc[user] = int(destinations[node, a])
        actions.append(row)
    end = jax.jit(lambda initial, cmd: jax.lax.scan(w.step, initial, cmd)[0])(s, j.asarray(actions))
    np.testing.assert_array_equal(end.node, loc)
    np.testing.assert_array_equal(end.collected, collected)
    np.testing.assert_array_equal(end.visits, visits)
    np.testing.assert_array_equal(end.remaining, demand)


def test_intrinsic_fisher_vs_autodiff():
    p = vime.init(9)
    x = j.linspace(-0.25, 0.25, 31)
    y = j.array([1.0, 0.5, -1.0])
    rng = jax.random.key(99)
    grad = jax.grad(lambda model: j.mean((vime.sample(model, rng, x)[0] - y) ** 2))(p)
    reference = 0.5 * sum(
        j.sum(mu_grad**2 * j.exp(-2 * s) + 0.5 * s_grad**2 * j.exp(-4 * s))
        for (_, s), (mu_grad, s_grad) in zip(p, grad)
    )
    np.testing.assert_allclose(vime.information(p, rng, x, y), reference, rtol=1.0e-5)
    raw = j.arange(1, 51, dtype=j.float32)[:, None, None]
    got = vime.normalize(raw).ravel()
    np.testing.assert_allclose(got[[0, 1, 2, 49],], [1.0, 2.0, 2.0, 50.0 / 29.5], rtol=1.0e-5)


def test_dual_and_mask(w):
    counts = j.array([[[0, 1, 10]], [[0, 1, 2]]])
    price = update_dual(j.array([[4.99, 1.0, 0.1]]), counts, 0.2)
    np.testing.assert_allclose(price, [[5.0, 1.0, 0.0]])
    x = model.features(w, w.reset(jax.random.key(0)))
    logits, _ = model.forward(model.init(3), jax.tree.map(lambda y: y[None], x), 0.55)
    assert np.all(jax.nn.softmax(logits[0])[~x[2]] == 0.0)


def test_first_coverage_award_respects_competition_and_sentinel():
    from indoor.train import first_credit

    ids = j.array([[0, 2, 3], [1, 2, 3], [0, 1, 3]])
    before = j.array([0, 1, 0])
    np.testing.assert_array_equal(first_credit(ids, before), [2, 0, 0])


def test_replay_ledger():
    from mcs.verify import verify

    verify(Path("showcase"))
