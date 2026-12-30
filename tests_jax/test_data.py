from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from mcs.data import load_scene, route


@pytest.mark.parametrize(
    ("city", "count", "first", "last"),
    [
        ("KAIST", 92, (1095.428782, 629.7122209), (1317.11736, 1123.510319)),
        ("Sanfrancisco", 536, (1335.713029, 6512.418896), (2708.002825, 4443.522481)),
    ],
)
def test_trace_frame_order_and_units(city, count, first, last):
    scene = load_scene(city)
    assert scene.xy.shape == (121, count, 2)
    np.testing.assert_allclose(scene.xy[0, 0], first, atol=0.001)
    np.testing.assert_allclose(scene.xy[-1, -1], last, atol=0.001)
    assert scene.arrivals.shape == (120, count) and scene.arrivals.all()
    assert scene.xy.dtype == np.float32
    assert scene.arrivals.dtype == np.bool_
    frozen = load_scene(city, "fixed", horizon=3, limit=5)
    assert frozen.xy.shape == (4, 5, 2)
    assert (frozen.xy == scene.xy[0, :5]).all()


def test_static_and_seeded_random_modes():
    original = load_scene("kaist", "static")
    assert original.xy.shape == (121, 187, 2)
    np.testing.assert_allclose(original.xy[0, 0] / original.extent, [0.36071429, 0.96662831])
    xyz = load_scene(mode="random", horizon=2, seed=7).xy
    assert (xyz == xyz[0]).all()
    np.testing.assert_array_equal(xyz[:, :8], load_scene("kaist", "random", 2, 8, 7).xy)
    assert not np.array_equal(xyz, load_scene("kaist", "random", 2, seed=8).xy)


def test_binary_arrivals_keep_time_and_weights():
    scene = load_scene("sf", "arrival", 240)
    assert scene.xy.shape == (241, 251, 2) and (scene.xy == scene.xy[0]).all()
    root = Path(__file__).resolve().parents[1] / "datasets" / "Sanfrancisco"
    np.testing.assert_array_equal(scene.arrivals, np.load(root / "arrival.npy").T)
    np.testing.assert_allclose(scene.weights, np.load(root / "poi_weights.npy"))
    assert scene.zones.shape == (9, 4)
    assert (scene.zones[:, :2] < scene.zones[:, 2:]).all()
    assert (scene.zones[:, 2:] < scene.extent).all()


@pytest.mark.parametrize("city", ["kaist", "sf"])
def test_road_masks_and_shortest_route(city):
    scene = load_scene(city)
    a, b = scene.edges.T
    n = len(scene.nodes)
    assert scene.neighbors.shape == (n, 9)
    assert scene.neighbors.dtype == np.int32
    assert ((scene.nodes >= 0) & (scene.nodes <= scene.extent)).all()
    np.testing.assert_array_equal(scene.neighbors[:, 0], np.arange(n))
    turns = scene.neighbors != np.arange(n)[:, None]
    assert turns.sum() == len(a)
    assert (scene.neighbors[a] == b[:, None]).any(axis=1).all()
    lengths = np.linalg.norm(scene.nodes[a] - scene.nodes[b], axis=1)
    assert lengths.min() > 0 and lengths.max() <= 120
    path = route(scene, 0, n - 1)
    assert path[0] == 0 and path[-1] == n - 1
    assert all(y in scene.neighbors[x] for x, y in pairwise(path))
    actual = np.linalg.norm(np.diff(scene.nodes[path], axis=0), axis=1).sum()
    graph = csr_matrix((lengths, (a, b)), (n, n))
    assert actual == pytest.approx(dijkstra(graph, indices=0)[-1])
    assert route(scene, 3, 3) == [3]
    if city == "kaist":
        assert n > 311  # Long WKT roads require intermediate waypoints.


def test_legacy_sf_grid():
    scene = load_scene("sf", legacy_grid=True)
    # Only east and north are legal at the lower-left boundary of the old grid.
    np.testing.assert_array_equal(scene.nodes[0], [0, 0])
    np.testing.assert_array_equal(np.nonzero(scene.neighbors[0])[0], [1, 3])
    with pytest.raises(ValueError, match="only available for SF"):
        load_scene("kaist", legacy_grid=True)


@pytest.mark.parametrize("road_map", [1, 2, 3])
def test_disconnected_maps(road_map):
    scene = load_scene(road_map=road_map)
    assert len(scene.nodes) < 311
    isolated = np.flatnonzero((scene.neighbors == np.arange(len(scene.nodes))[:, None]).all(1))
    start = int(isolated[0])
    assert route(scene, start, (start + 1) % len(scene.nodes)) == []


@pytest.mark.parametrize(
    "args",
    [
        ("kaist", "mobile", 121),
        ("sf", "arrival", 241),
        ("kaist", "arrival"),
        ("sf", "fixed", 0),
        ("unknown",),
        ("kaist", "unknown"),
    ],
)
def test_invalid_input(args):
    with pytest.raises(ValueError):
        load_scene(*args)


def test_custom_csv_is_sorted_and_validated(tmp_path):
    directory = tmp_path / "Sanfrancisco"
    directory.mkdir()
    path = directory / "ground_trajs.csv"
    header = "id,timestamp,y_distance,x_distance\n"
    rows = "5,15,93,92\n1,0,15,14\n5,0,7,6\n1,15,13,12\n"
    path.write_text(header + rows)
    scene = load_scene("sf", horizon=1, root=tmp_path)
    np.testing.assert_array_equal(scene.xy, [[[14, 15], [6, 7]], [[12, 13], [92, 93]]])
    path.write_text(header + rows.replace("5,15", "1,15"))
    with pytest.raises(ValueError, match="exactly one"):
        load_scene("sf", horizon=1, root=tmp_path)
