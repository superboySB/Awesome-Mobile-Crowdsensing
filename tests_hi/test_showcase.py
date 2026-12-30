"""Regression checks for the task-specific policy and offline replay."""

from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.verify import verify


def test_published_episode():
    verify(Path("showcase"))


def test_team_potential_endpoints():
    from hi import maps, ppo, world

    m = maps.read("NCSU")
    s = world.reset(m, jax.random.key(3), False)
    assert ppo.utility(s, 0, 0) == 0
    s = s._replace(cost=j.full(4, 0.12), load=s.load * 0.3)
    np.testing.assert_allclose(ppo.utility(s, world.STEPS, 32), world.measures(s, 32, 0.0)[4])


def test_parallel_beta_proposals():
    from hi import ppo

    shape = j.broadcast_to(j.array([1.02, 6.0, 3.0, 2.0]), (50000, 4))
    sampled = np.asarray(ppo.beta_draw(jax.random.key(123), shape))
    assert ((sampled > 0) & (sampled < 1)).all()
    a, b = np.split(np.asarray(shape[0]), 2)
    np.testing.assert_allclose(sampled.mean(0), a / (a + b), atol=0.004)
    np.testing.assert_allclose(sampled.var(0), a * b / (a + b) ** 2 / (a + b + 1), atol=0.001)
