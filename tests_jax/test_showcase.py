"""Regression checks for the task-specific policy and offline replay."""

from pathlib import Path

import jax
import jax.numpy as j

from mcs.verify import verify


def test_published_episode():
    verify(Path("showcase"))


def test_bounded_causal_prediction():
    from gcrl import model
    from gcrl.world import World

    w = World()
    p = model.init(jax.random.key(42), gated=True)["motion"]
    state = w.reset(j.full((w.site.users, 2), 32.0), jax.random.key(10), 1.0)
    predicted = model.motion(w, p, state)
    assert j.max(j.abs(predicted - state.people)) <= 0.025 * w.site.stride + 1e-6
