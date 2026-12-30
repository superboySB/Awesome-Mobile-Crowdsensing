"""Regression checks for the task-specific policy and offline replay."""

from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.verify import verify


def test_published_episode():
    verify(Path("showcase"))


def test_steering_distillation_only_uses_intervened_samples():
    from cubic import model, train
    from cubic.env import World

    w = World("KAIST")
    p = model.init(99)
    (_, rejected), data = jax.jit(
        lambda p: train.rollout(w, p, jax.random.key(5), 2, 1.0, 0.37, 0.75, 0.08)
    )(p)
    old = train.loss(p, data)[0]
    total = train.loss(p, data, 0.08)[0]
    assert total > old and np.isfinite(total) and (rejected >= 0).all()
    h, rows = data
    goal, mask = rows[-1]
    off = (h, (*rows[:-1], (goal, j.zeros_like(mask))))
    np.testing.assert_allclose(train.loss(p, off, 0.08)[0], old)
    entropy = train.loss(p, data)[1][1]
    centered = train.loss(p, data, 0.08, entropy)[0]
    far = train.loss(p, data, 0.08, entropy + 1.0)[0]
    np.testing.assert_allclose(far - centered, 6 * 0.03, atol=1e-5)
