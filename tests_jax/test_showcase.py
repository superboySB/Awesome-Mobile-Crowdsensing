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


def test_geographic_registration():
    import numpy as np

    from gcrl.data import ROOT, SITES
    from gcrl.show import GEO, bounds, coords
    from gcrl.view import GEOMETRY
    from mcs.atlas import covers

    for city, site in SITES.items():
        window, _ = GEOMETRY[city]
        assert covers(city, window)
        source = np.genfromtxt(ROOT / f"{site.folder}.csv", delimiter=",", names=True)
        for axis, (geo, local) in enumerate((("longitude", "x"), ("latitude", "y"))):
            origin = window[0][axis]
            grid = site.extent[axis]
            cell = (source[geo] - origin) * grid / (window[1][axis] - origin)
            # Upstream quantises continuous positions to the cell's SW corner.
            assert np.all(
                (-1e-6 <= cell - source[local]) & (cell - source[local] <= 1.000001)
            )
    data = {"geo": GEO, "extent": SITES["ncsu"].extent}
    x, y, width, height = bounds(data)
    np.testing.assert_allclose(coords(data)((0, 0)), (x, y + height))
    np.testing.assert_allclose(coords(data)(data["extent"]), (x + width, y))
    svg = Path("showcase/preview.svg").read_text()
    assert "data:image/webp;base64" in svg and "OpenStreetMap contributors" in svg
