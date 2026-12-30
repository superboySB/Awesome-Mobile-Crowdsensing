"""Resolve stored car decisions against the original directed GraphML and render offline."""

import heapq
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import fetch, maps


def road_network(city):
    _, file, pairs, _ = fetch.checked(city)

    tree = ET.parse(file)
    names = {k.get("id"): k.get("attr.name") for k in tree.findall("{*}key")}

    def fields(row):
        return {names[field.get("key")]: field.text for field in row}

    positions = {}
    for row in tree.iterfind(".//{*}node"):
        values = fields(row)
        positions[row.get("id")] = maps.project(city, values["x"], values["y"])
    road = {i: {} for i in positions}
    for e in tree.iterfind(".//{*}edge"):
        a, b = e.get("source"), e.get("target")
        values = fields(e)
        dist = float(values["length"])
        if b in road[a] and road[a][b][0] <= dist:
            continue
        coords = [positions[a], positions[b]]
        geometry = values.get("geometry", "")
        if geometry.startswith("LINESTRING ("):
            coords = [maps.project(city, *v.split()) for v in geometry[12:-1].split(",")]
            # Some readers preserve an opposite-direction OSM geometry.
            if a != b and np.allclose(coords[0], positions[b], rtol=0, atol=0.02):
                coords.reverse()
            if not np.allclose([coords[0], coords[-1]], [positions[a], positions[b]], rtol=0, atol=0.02):
                raise ValueError(f"Disconnected edge geometry {a} → {b}")
        road[a][b] = (dist, coords)
    pairs = json.loads(pairs.read_text())
    nodes = list(pairs)

    def route(i, k):
        source, dst = nodes[i], nodes[k]
        q = [(0.0, source)]
        best = {source: 0.0}
        previous = {}
        while q:
            cost, here = heapq.heappop(q)
            if cost > best[here]:
                continue
            if here == dst:
                break
            for nxt, (length, _) in road[here].items():
                update = cost + length
                if update < best.get(nxt, np.inf):
                    previous[nxt] = here
                    best[nxt] = update
                    heapq.heappush(q, (update, nxt))
        if dst not in best or abs(best[dst] - pairs[source][dst]) > 1e-2:
            raise ValueError((source, dst, best.get(dst), pairs[source][dst]))
        result = [positions[dst]]
        while dst != source:
            prev = previous[dst]
            result = road[prev][dst][1][:-1] + result
            dst = prev
        return result

    return [line for neighbors in road.values() for _, line in neighbors.values()], route


def rnd(v):
    return np.asarray(v, float).round(4).tolist()


def wgs84(city, locations):
    return [[round(v, 8) for v in maps.lonlat(city, p)] for p in locations]


def episode(city, m, road, initial, pos, relay, nodes, load, sent, events, metrics):
    """Create the same geographic trace from online and archived holdout episodes."""
    lines, route = road
    points = rnd(m.points)
    current = np.asarray(initial.node)
    frames = [
        {
            "step": 0,
            "pos": rnd(initial.pos),
            "paths": [[], []],
            "relay": [],
            "load": rnd(initial.load),
            "sent": [0] * 4,
            "links": [],
            "collection": 0.0,
        }
    ]
    total = float(initial.load.sum())
    for t, nxt in enumerate(nodes):
        paths = [rnd(route(int(a), int(b))) for a, b in zip(current, nxt, strict=True)]
        links = []
        if events is not None:
            agent, pid, success = events
            links = [
                [int(agent[t, k]), int(pid[t, k]), float(success[t, k])]
                for k in np.flatnonzero(success[t] > 0)
            ]
        frames.append(
            {
                "step": t + 1,
                "pos": rnd(pos[t]),
                "paths": paths,
                "relay": relay[t].tolist(),
                "load": rnd(load[t]),
                "sent": rnd(sent[t]),
                "links": links,
                "collection": float(1 - load[t].sum() / total),
            }
        )
        current = nxt
    for frame, node in zip(frames, [initial.node, *nodes], strict=True):
        frame["nodes"] = np.asarray(node).tolist()
        frame["lonlat"] = wgs84(city, frame["pos"])
        frame["routes_lonlat"] = [wgs84(city, path) for path in frame["paths"]]
        if len(points) > 1:
            frame["points"] = points[frame["step"]]
    west, south, east, north = maps.AREA[city][:4]
    return {
        "city": city,
        "frames": frames,
        "points": points[0],
        "extent": rnd(m.bounds),
        "roads": [rnd(seg) for seg in lines],
        "metrics": metrics,
        "has_links": events is not None,
        "geo": {
            "crs": "EPSG:4326",
            "coordinates": ["longitude", "latitude"],
            "simulation_axes_m": ["south", "east"],
            "bounds": [[west, south], [east, north]],
            "road_source": fetch.BASE + fetch.files(city)[1],
            "routing": "directed GraphML / length / Dijkstra",
            "points_lonlat": wgs84(city, points[0]),
        },
    }


def render(root):
    import jax

    from . import campus, world

    params = json.loads((root / "map.json").read_text())
    city = params["city"]
    mode = params.pop("relay_mode", "legacy")
    m = maps.read(**params)
    initial = world.reset(m, jax.random.key(9832), False)
    road = road_network(city)
    results = json.loads((root / "results.json").read_text())
    traces = {}
    for file in sorted(root.glob("*.npz")):
        with np.load(file, allow_pickle=False) as tape:
            events = (tape["agent"], tape["point"], tape["amount"]) if "amount" in tape else None
            traces[file.stem] = episode(
                city,
                m,
                road,
                initial,
                tape["pos"],
                tape["relay"],
                tape["nodes"],
                tape["load"],
                tape["sent"],
                events,
                results[file.stem]["original"],
            )
    if not traces:
        raise ValueError("No evaluation archives found. Run hi test first.")
    (root / "replay.html").write_text(campus.page(traces, mode), encoding="utf-8")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
