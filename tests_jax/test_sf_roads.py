"""Rebuild and exercise the one-way DataSF graph without network access."""

import gzip
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from datasets.Sanfrancisco.build_streets import graph
from mcs.data import load_scene, route
from mcs.world import Config, World

DATA = Path(__file__).resolve().parents[1] / "datasets" / "Sanfrancisco"


def test_sf_rebuild_and_connectivity():
    source = gzip.decompress((DATA / "streets.csv.gz").read_bytes())
    with pytest.raises(ValueError, match="snapshot differs"):
        graph(source[:-1])
    built = graph(source)
    with np.load(DATA / "streets.npz", allow_pickle=False) as tables:
        for name, values in built.items():
            np.testing.assert_array_equal(tables[name], values, strict=True)
    scene = load_scene("sf")
    np.testing.assert_array_equal(scene.nodes, built["nodes"])
    np.testing.assert_array_equal(scene.edges, built["edges"])
    assert scene.nodes.shape == (9037, 2)
    assert scene.edges.shape == (18776, 2)
    assert np.count_nonzero(built["junction"]) == 4085
    adj = csr_matrix((np.ones(len(scene.edges)), scene.edges.T), shape=(len(scene.nodes),) * 2)
    assert connected_components(adj, directed=True, connection="strong", return_labels=False) == 1
    assert np.diff(adj.indptr).max() == 6
    assert (adj - adj.T).nnz == 2 * 4582


def test_sf_direction_and_projection():
    scene = load_scene("sf")
    with np.load(DATA / "streets.npz", allow_pickle=False) as archive:
        by_id = {int(cnn): i for i, cnn in enumerate(archive["junction"]) if cnn}
    # CNN 100000 (01ST ST) runs from f_node to t_node only.
    a, b = by_id[30731000], by_id[24666000]
    assert route(scene, a, b) == [a, b]
    assert len(route(scene, b, a)) > 2
    expected = np.array([[-122.399148598, 37.791016649], [-122.398589511, 37.790571225]])
    scale = np.ptp(scene.bounds, axis=0) / scene.extent
    lonlat = scene.bounds[0].astype(float) + scene.nodes[[a, b]] * scale
    np.testing.assert_allclose(lonlat, expected, atol=4e-6, rtol=0)
    # CNN 159000 is T-only. CNN 114000 allows both directions.
    f, t = by_id[33560000], by_id[27193000]
    assert f in scene.neighbors[t] and t not in scene.neighbors[f]
    f, t = by_id[24494000], by_id[50034000]
    assert f in scene.neighbors[t] and t in scene.neighbors[f]
    # Coincident but distinct municipal junctions must not be spliced.
    i, k = by_id[35053000], by_id[34175000]
    np.testing.assert_array_equal(scene.nodes[i], scene.nodes[k])
    assert k not in scene.neighbors[i] and i not in scene.neighbors[k]


def test_sf_car_step_obeys_one_way_street():
    world = World(Config(city="sf", road=True, drones=0, cars=1, horizon=2, limit=4))
    assert world.road_steps is None
    state = world.reset(jax.random.key(1))
    nodes, neighbors = world.map.nodes, np.asarray(world.map.neighbors)
    with np.load(DATA / "streets.npz", allow_pickle=False) as archive:
        a, b = [int(np.flatnonzero(archive["junction"] == k)[0]) for k in (30731000, 24666000)]
    state = state._replace(node=jnp.array([a]), pos=nodes[jnp.array([a])])
    action = jnp.asarray(np.flatnonzero(neighbors[a] == b), dtype=jnp.int32)
    step, *_ = world.advance(state, action)
    assert int(step.node[0]) == b
    assert step.energy[0] < state.energy[0]
    nxt, valid, _ = world.options(step)
    assert not np.any(np.all(np.asarray(nxt[0])[np.asarray(valid[0])] == np.asarray(nodes[a]), axis=-1))
