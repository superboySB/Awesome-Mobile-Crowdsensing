import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import pytest

from mcs.ec3.learn import GAMMA, Train, build, nstep, sample
from mcs.ec3.policy import episode, make_actor
from mcs.ec3.world import RELOCATE, jain, legal, metrics, raster, reset, scene, step


def test_five_upstream_transitions():
    rows = json.loads(Path(__file__).with_name("ec3_env0.json").read_text())
    s, points = reset(), j.asarray(scene())
    assert not RELOCATE.size
    assert points.shape == (256, 3)
    assert raster(s, points).shape == (2, 80, 80, 3)
    for row in rows:
        s, reward = step(s, points, j.asarray(row["action"]))
        np.testing.assert_allclose(s.pos, row["pos"], atol=1e-6)
        np.testing.assert_array_equal(s.collisions, row["collisions"])
        np.testing.assert_allclose(reward, row["reward"], atol=1e-4)
        np.testing.assert_allclose(s.energy, row["energy"], atol=.001)
        assert s.visits.sum() == row["visits"]


def test_packet_mass_is_conserved_and_exhausted_contacts_count():
    points = j.tile(j.array([8., 8., 1.]), (256, 1))
    s = reset()
    for _ in range(4):
        s, reward = step(s, points, j.zeros((2, 2)))
    assert (s.remaining == 0).all()
    assert (s.visits == 8).all()
    assert (reward == 0).all()
    assert (500 - s.energy).sum() == pytest.approx(256)
    assert metrics(s, points)["efficiency"] == pytest.approx(500 / 256)
    assert jain(j.zeros(4)) == 0


def test_nstep_has_no_cross_episode_bootstrap():
    x = j.arange(8.)[:, None]
    result = nstep(x, x, j.ones_like(x))
    assert result.nxt[0, 0] == 5
    assert result.ret[2, 0] == pytest.approx(sum(GAMMA**i for i in range(5)))
    assert result.discount[2] == pytest.approx(GAMMA**5)
    assert (result.discount[3:] == 0).all()
    assert result.ret[-1, 0] == 1
    idx, weight = sample(j.array([1., 9., 0., 0.]), jax.random.key(0), 100, .5)
    assert (idx == 1).sum() == 90
    assert weight.min() == pytest.approx(1 / 3)


def test_resampling_and_full_horizon_guidance():
    points = scene(30000, 1.)
    assert legal(j.asarray(points[:, :2])).all()
    np.testing.assert_array_equal(points, scene(30000, 1.))
    assert not np.array_equal(points, scene(30001, 1.))
    row, history = episode(points, make_actor(0), jax.random.key(42), method="hover", tape=True)
    assert history.pos.shape == (500, 2, 2)
    assert legal(history.pos).all()
    assert row["collection"] > .9
    assert np.isfinite(list(row.values())).all()


def test_first_update_modifies_both_agents_and_targets():
    cfg = Train(rounds=2, worlds=1, batches=2, batch_size=16)
    before, update = build(cfg)
    after, loss = update(before, j.asarray(scene()[None]), j.array(0))
    assert j.isfinite(loss).all()
    assert (after.priority[:500] > 0).all()
    assert (after.priority[500:] == 0).all()
    for field in ("actor", "critic", "target_actor", "target_critic"):
        old = getattr(before, field)[-1][0]
        new = getattr(after, field)[-1][0]
        assert j.any(old != new, axis=(1, 2)).all()
