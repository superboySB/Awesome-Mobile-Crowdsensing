"""Load the bundled traces and build fixed-shape tables for JAX.

The frame is east/north in metres, with the origin at the south-west corner.
Use each trajectory's named metric columns instead of the old angular grid
coordinates. San Francisco street geometry is projected into that map frame.
"""

from __future__ import annotations

import ast
import heapq
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .tracks import read_tracks

_DATA = Path(__file__).resolve().parents[1] / "datasets"
_CITIES = {
    "kaist": (
        "KAIST",
        ((127.3475, 36.3597), (127.3709, 36.3793)),
        (2100.207579, 2174.930951),
    ),
    "sf": ("Sanfrancisco", ((-122.4620, 37.7441), (-122.3829, 37.8137)), (6951, 7734)),
}
# Legacy Sanfrancisco/env_config.py rectangles in its 7910 x 6960 grid.
_SF_ZONES = np.array(
    [
        (4180, 3180, 4370, 3370),
        (4280, 2880, 4470, 3020),
        (5020, 4050, 5200, 4200),
        (6580, 4090, 7100, 4450),
        (6880, 4380, 7240, 4680),
        (5660, 4000, 6300, 4360),
        (6060, 4350, 6880, 5200),
        (5540, 4360, 6130, 4960),
        (5830, 5020, 6010, 5190),
    ]
) / [7910, 6960, 7910, 6960]
_CAR_STEP = 8 * 15  # 8 m/s over one 15 s slot


class Scene(NamedTuple):
    xy: np.ndarray  # [T+1,N,2], initial frame followed by each step
    extent: np.ndarray  # [2], width and height in metres
    arrivals: np.ndarray  # [T,N], row t is for the transition t -> t+1
    weights: np.ndarray  # [N]
    bounds: np.ndarray  # [2,2], ((west,south),(east,north)) in degrees
    zones: np.ndarray  # [Z,4], rectangular no-fly zones (west,south,east,north)
    nodes: np.ndarray  # [R,2], road vertices in metres
    neighbors: np.ndarray  # [R,9], stay/E/W/N/S/NE/SE/NW/SW, unavailable -> self
    edges: np.ndarray  # [E,2], directed pairs of vertex indices


def _static(directory: Path, city: str) -> tuple[np.ndarray, np.ndarray]:
    if city == "sf":
        points = np.load(directory / "poi_location.npy", allow_pickle=False)
        weights = np.load(directory / "poi_weights.npy", allow_pickle=False)
    else:
        # Read only the literal array. The legacy config also contains expressions.
        tree = ast.parse((directory / "old_env_config.py").read_text())
        config = tree.body[0].value
        values = next(v for k, v in zip(config.keys, config.values) if k.value == "poi")
        points = np.array(ast.literal_eval(values))
        weights = np.ones(len(points))
    # Legacy static maps use screen coordinates with y increasing south.
    return np.stack((points[:, 0], 1 - points[:, 1]), axis=1), weights


def _roads(directory: Path, bounds: np.ndarray, extent: np.ndarray, road_map: int):
    """Use the KAIST prototype's bidirectional roads and optional closure sets."""
    removed = set(json.loads((directory / "road_map.json").read_text())[str(road_map)])
    graph = ET.parse(directory / "map_0.graphml").getroot()
    keys = {entry.get("id"): entry.get("attr.name") for entry in graph.findall("{*}key")}

    def attributes(entry):
        return {keys[item.get("key")]: item.text for item in entry.findall("{*}data")}

    index, vertices = {}, []
    for node in graph.iterfind(".//{*}node"):
        if int(node.get("id")) in removed:
            continue
        index[node.get("id")] = len(vertices)
        values = attributes(node)
        vertices.append((float(values["x"]), float(values["y"])))

    scale = extent / (bounds[1] - bounds[0])
    nodes = list((np.asarray(vertices) - bounds[0]) * scale)
    segments, seen = set(), set()
    for edge in graph.iterfind(".//{*}edge"):
        a, b = index.get(edge.get("source")), index.get(edge.get("target"))
        if a is None or b is None:
            continue
        wkt = attributes(edge).get("geometry")
        if wkt:
            coords = wkt.split("(", 1)[1].rstrip(")").split(",")
            points = tuple(tuple(map(float, p.split())) for p in coords)
        else:
            points = (vertices[a], vertices[b])
        # Merge reversed copies while retaining distinct parallel curves.
        key = min(points, points[::-1])
        if key in seen:
            continue
        seen.add(key)
        line = (np.asarray(points) - bounds[0]) * scale
        lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
        arc = np.r_[0, lengths.cumsum()]
        parts = max(math.ceil(arc[-1] / _CAR_STEP), 3 if a == b else 1)
        if parts > 1:
            # Subdivide by travelled distance along the polyline, not the chord.
            samples = np.linspace(0, arc[-1], parts + 1)[1:-1]
            for point in np.stack([np.interp(samples, arc, col) for col in line.T], axis=1):
                segments.add((a, len(nodes)))
                a = len(nodes)
                nodes.append(point)
        segments.add((a, b))
    return np.asarray(nodes, dtype=np.float32), np.asarray(sorted(segments), dtype=np.int32)


def _grid(extent: np.ndarray):
    """The synthetic four-connected graph used by legacy SF experiments."""
    axes = [np.linspace(0, size, math.ceil(size / _CAR_STEP) + 1) for size in extent]
    nodes = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    idx = np.arange(len(nodes), dtype=np.int32).reshape(-1, len(axes[0]))
    horizontal = np.stack([idx[:, :-1], idx[:, 1:]], axis=-1).reshape(-1, 2)
    vertical = np.stack([idx[:-1], idx[1:]], axis=-1).reshape(-1, 2)
    return nodes.astype(np.float32), np.vstack([horizontal, vertical])


def _sf_roads(directory: Path, bounds: np.ndarray, extent: np.ndarray):
    """DataSF road directions are already encoded in the sparse edge list."""
    path = directory / "streets.npz"
    if not path.exists():
        # A custom trajectory root can reuse the published city graph.
        path = _DATA / _CITIES["sf"][0] / "streets.npz"
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["bounds"], bounds) or not np.array_equal(data["extent"], extent):
            raise ValueError(f"SF road graph uses a different coordinate frame: {path}")
        return data["nodes"], data["edges"]


def _neighbors(nodes: np.ndarray, edges: np.ndarray) -> np.ndarray:
    directions = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)])
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    neighbors = np.repeat(np.arange(len(nodes), dtype=np.int32)[:, None], 9, axis=1)
    delta = nodes[edges[:, 1]] - nodes[edges[:, 0]]
    cosine = (delta / np.linalg.norm(delta, axis=1, keepdims=True)) @ directions.T
    # Allocate the best-aligned turns first. When two roads point in the same
    # direction, use the nearest unused slot to preserve every turn.
    slots = np.argsort(-cosine, axis=1, kind="stable") + 1
    for i in np.argsort(-cosine.max(axis=1), kind="stable"):
        a, b = edges[i]
        for slot in slots[i]:
            if neighbors[a, slot] == a:
                neighbors[a, slot] = b
                break
        else:
            raise ValueError(f"More than eight outgoing roads at vertex {a}")
    return neighbors


def load_scene(
    city: str = "kaist",
    mode: str = "mobile",
    horizon: int = 120,
    limit: int | None = None,
    seed: int = 0,
    *,
    root: str | Path | None = None,
    road_map: int = 0,
    legacy_grid: bool = False,
) -> Scene:
    """Prepare a scene without network access or a GPU.

    root is a replacement datasets directory with the same city subfolders.
    fixed freezes the CSV at its first frame. static loads legacy normalized
    POIs. arrival additionally uses SF's binary schedule. A positive limit
    keeps the first N targets in id order, as in cut_points. Set legacy_grid
    only for experiments using the original synthetic SF street grid.
    """
    city = city.lower()
    if city == "sanfrancisco":
        city = "sf"
    if city not in _CITIES or mode not in (
        "mobile",
        "fixed",
        "random",
        "static",
        "arrival",
    ):
        raise ValueError(f"Unknown city or mode: {city}/{mode}")
    if horizon < 1 or (limit is not None and limit < -1):
        raise ValueError("horizon must be positive and limit must be at least -1")
    if road_map not in (0, 1, 2, 3) or (city == "sf" and road_map):
        raise ValueError("road_map 1, 2 and 3 are only available for KAIST")
    if legacy_grid and city != "sf":
        raise ValueError("legacy_grid is only available for SF")
    folder, bounds, extent = _CITIES[city]
    directory = (_DATA if root is None else Path(root)) / folder
    bounds = np.array(bounds)
    extent = np.array(extent, dtype=np.float32)
    if mode == "arrival" and city != "sf":
        raise ValueError("arrival.npy is only available for SF")
    if mode in ("static", "arrival"):
        positions, weights = _static(directory, city)
        xy = positions[None] * extent
    else:
        xy = read_tracks(directory / "ground_trajs.csv").xy
        weights = np.ones(xy.shape[1])
        if mode == "random":
            xy = np.random.default_rng(seed).random((1, len(weights), 2)) * extent
    if (
        not len(weights)
        or weights.shape != (xy.shape[1],)
        or not np.all(np.isfinite(weights) & (weights > 0))
    ):
        raise ValueError("Expected one finite positive weight per target")
    n = min(limit, len(weights)) if limit and limit > 0 else len(weights)
    if mode == "mobile":
        if horizon >= len(xy):
            raise ValueError(f"Trace supplies only {len(xy) - 1} steps")
        xy = xy[: horizon + 1, :n]
    else:
        xy = np.broadcast_to(xy[:1, :n], (horizon + 1, n, 2))
    if not np.all((xy >= 0) & (xy <= extent)):
        raise ValueError("Target coordinates outside the city extent")
    if mode == "arrival":
        schedule = np.load(directory / "arrival.npy", allow_pickle=False)
        if schedule.ndim != 2 or schedule.shape[0] != len(weights) or schedule.shape[1] < horizon:
            raise ValueError("Arrival schedule does not cover the requested targets and horizon")
        if not np.isin(schedule, (0, 1)).all():
            raise ValueError("Arrival schedule must be binary")
        arrivals = schedule[:n, :horizon].T.astype(bool)
    else:
        arrivals = np.ones((horizon, n), dtype=bool)
    if city == "sf" and not legacy_grid:
        nodes, edges = _sf_roads(directory, bounds, extent)
    else:
        nodes, segments = _grid(extent) if legacy_grid else _roads(directory, bounds, extent, road_map)
        edges = np.unique(np.vstack((segments, segments[:, ::-1])), axis=0)
    zones = (
        (_SF_ZONES * np.tile(extent, 2)).astype(np.float32) if city == "sf" else np.empty((0, 4), np.float32)
    )
    return Scene(
        xy.astype(np.float32),
        extent,
        arrivals,
        weights[:n].astype(np.float32),
        bounds.astype(np.float32),
        zones,
        nodes,
        _neighbors(nodes, edges),
        edges,
    )


def route(scene: Scene, start: int, goal: int) -> list[int]:
    """A* over valid car transitions. Return vertex indices with endpoints, or [] if unreachable."""
    nodes = np.asarray(scene.nodes, dtype=np.float64)
    neighbors = np.asarray(scene.neighbors)
    if not (0 <= start < len(nodes) and 0 <= goal < len(nodes)):
        raise ValueError("Route endpoints must be valid road node indices")
    remaining = np.linalg.norm(nodes - nodes[goal], axis=1)
    queue = [(remaining[start], 0.0, start)]
    costs, previous = {start: 0.0}, {}
    while queue:
        _, cost, here = heapq.heappop(queue)
        if here == goal:
            path = [goal]
            while path[-1] != start:
                path.append(previous[path[-1]])
            return path[::-1]
        if cost > costs[here]:
            continue
        for dest in neighbors[here].tolist():
            if dest == here:
                continue
            candidate = cost + math.dist(nodes[here], nodes[dest])
            if candidate < costs.get(dest, math.inf):
                costs[dest], previous[dest] = candidate, here
                heapq.heappush(queue, (candidate + remaining[dest], candidate, dest))
    return []
