"""Regression checks for the task-specific policy and offline replay."""

import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.verify import verify


def test_published_episode():
    verify(Path("showcase"))


def test_paired_demand_comparisons():
    from efresh.paired import compare

    for name in ("reserve", "trim", "volume"):
        directory = Path("experiments/efresh") / f"{name}-eval"
        assert compare(directory) == json.loads((directory / "paired.json").read_text())
        report = json.loads((directory / "results.json").read_text())
        for method, comparisons in compare(directory)["learned_minus"].items():
            for metric, estimate in comparisons.items():
                diff = report["learned"]["shifted"][metric] - report[method]["shifted"][metric]
                np.testing.assert_allclose(estimate["difference"], diff, atol=0.001)


def test_tangent_reservation_respects_upload_time():
    from efresh import mission as m

    demand = j.array([0.01, 0.2, 7.8, 9.1, 0.0])
    speed, rate, available = 0.1, 0.8, 43.0
    time = m.capacity_time(demand, speed, rate, available)
    assert time > available / (1 + 4 * speed / rate)
    np.testing.assert_allclose(time + j.minimum(demand, speed * time).sum() / rate, available, atol=2e-5)
    assert m.capacity_time(j.zeros(4), 0.4, rate, available) == 0


def test_three_tangents_leave_enough_time_on_dense_clusters():
    from efresh import mission as m

    rng = np.random.default_rng(31)
    demand = rng.exponential(2.0, (256, 64)).astype(np.float32)
    demand[rng.random(demand.shape) > 0.6] = 0
    speed = 0.4 / ((demand > 0).sum(1) + 0.001)
    rate = np.geomspace(0.01, 20.0, len(demand))
    available = rng.uniform(0, 60.0, size=len(demand))
    collection = np.asarray(jax.vmap(m.capacity_time)(demand, speed, rate, available))
    upload = np.minimum(demand, (speed * collection)[:, None]).sum(1) / rate
    assert (collection >= 0.0).all()
    assert (upload + collection <= available + 2e-5).all()


def test_shortened_approach_preserves_serviceable_set():
    from efresh import mission as m

    s = m.reset(jax.random.key(0), 64, False)
    proposed = m.POS[:64] - s.pos
    trimmed = m.trim_leg(s, proposed)
    before = m.distance((s.pos + proposed)[:, None] - m.POS) <= 60.0
    after = m.distance((s.pos + trimmed)[:, None] - m.POS) <= 60.0
    assert (after | ~before).all()
    assert (m.distance(trimmed) <= m.distance(proposed) + 1e-4).all()
    assert (m.distance(trimmed) < m.distance(proposed) - 0.1).any()
