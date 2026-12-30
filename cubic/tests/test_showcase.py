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


def test_geographic_registration_and_occupancy():
    from cubic.data import load
    from cubic.plots import LIMITS
    from cubic.show import GEO, bounds, coords, occupancy
    from mcs.atlas import covers

    assert all(covers(city, window) for city, window in LIMITS.items())
    size, points, _, _, _, people, visits, _ = load("KAIST")
    np.testing.assert_allclose(size, GEO["metres"])
    data = {"geo": GEO, "extent": size}
    x, y, width, height = bounds(data)
    np.testing.assert_allclose(coords(data)((0, 0)), (x, y + height))
    np.testing.assert_allclose(coords(data)(size), (x + width, y))
    for frame in people:
        density = occupancy(frame)
        count = ((frame >= 0) & (frame < size)).all(-1).sum()
        assert sum(n for _, _, n in density) == count
        assert all(0 <= u < size[0] and 0 <= v < size[1] for u, v, _ in density)
    # Distinguish local pedestrian coordinates from geometry still in source metres.
    active = np.diff(visits, axis=0, prepend=0) > 0
    distance = np.linalg.norm(people[:, :, None] - points, axis=-1).min(1)
    assert np.count_nonzero(active) == 3160
    assert distance[active].max() < 50
    svg = Path("showcase/preview.svg").read_text()
    assert "data:image/webp;base64" in svg and "OpenStreetMap contributors" in svg
