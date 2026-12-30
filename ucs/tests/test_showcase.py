"""Regression checks for the task-specific policy and offline replay."""

from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.verify import verify


def test_published_episode():
    verify(Path("showcase"))


def test_deadline_features_are_local_and_backward_compatible():
    from ucs import model
    from ucs.env import City

    city = City("bj")
    s = city.reset(jax.random.key(0))._replace(t=j.array(110))
    obs = model.observe(city, s, True)
    np.testing.assert_allclose(obs[1][..., :7], model.observe(city, s)[1])
    assert obs[1].shape[-1] == 10
    far = j.linalg.norm(s.pos[0] - city.points, axis=1) > 500
    hidden = s._replace(last=j.where(far, 2000.0, s.last))
    np.testing.assert_allclose(obs[1][0], model.observe(city, hidden, True)[1][0])
    logits, _, _ = model.policy(model.init(city, 0, True)[0], obs, model.memory())
    assert j.isfinite(logits).all()


def test_independent_clock_diagnostic():
    import json

    from ucs.timeline import inversions

    rows = inversions(json.loads(Path("showcase/trace.json").read_text()))
    np.testing.assert_allclose(
        rows, [[59, 104, 0, 19.349, 2, 7.5], [128, 71, 0, 19.029, 2, 7.5]], atol=0.002
    )
