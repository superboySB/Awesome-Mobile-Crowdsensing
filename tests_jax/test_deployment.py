import jax
import numpy as np
import pytest

from mcs import deployment, episode
from mcs.world import Config, World


def test_staging_changes_only_cars_and_uses_no_hidden_requests():
    cfg = {
        "road": True,
        "road_map": 3,
        "drones": 4,
        "cars": 4,
        "charging": True,
        "radio": "scheduled",
        "pd": True,
    }
    old = World(Config(**cfg))
    new = World(Config(**cfg, staging="connected"))
    k1, k2 = jax.random.split(jax.random.key(4))
    a, b, c = old.reset(k1), new.reset(k1), new.reset(k2)
    np.testing.assert_array_equal(a.events, b.events)
    np.testing.assert_array_equal(a.pos[:4], b.pos[:4])
    np.testing.assert_array_equal(b.node, c.node)
    assert not np.array_equal(b.events, c.events)
    assert len(np.unique(b.node)) == 4
    assert np.asarray(new.station_distance(b.pos[4:]) > 100).all()
    assert (np.isfinite(new.road_steps[b.node]).sum(1) >= 3).all()
    np.testing.assert_array_equal(b.pos[4:], new.map.nodes[b.node])
    keys = episode.paired_keys(9000, 64)
    baseline = deployment.bound(old, keys)
    staged = deployment.bound(new, keys)
    assert staged["components"] == baseline["components"] == 51
    assert baseline["reachable"] < staged["reachable"] <= staged["any_start"]


def test_placement_bounds_and_prerequisites():
    with pytest.raises(ValueError):
        Config(staging="connected")
    with pytest.raises(ValueError):
        Config(staging="connected", road=True, cars=0)
    nodes = np.array([[0.0, 0.0], [3.0, 3.0]])
    cost = np.array([[0.0, np.inf], [np.inf, 0.0]])
    ids = deployment.sites(nodes, np.array([3.0, 3.0]), cost, 2, 1.0)
    assert set(ids) == {0, 1}
    with pytest.raises(ValueError):
        deployment.sites(nodes, np.array([3.0, 3.0]), cost, 3, 1.0)
