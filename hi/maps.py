"""Convert OSM vertices and clustered or moving demand to campus coordinates in metres."""

import csv
import json
import xml.etree.ElementTree as ET
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from .fetch import checked

AREA = {
    "NCSU": (-78.6988, 35.7651, -78.6628, 35.7896, 2718.39452728, 3255.49133059),
    "purdue": (-86.93, 40.4203, -86.9103, 40.4313, 1221.4710884, 1671.89956664),
}


class Map(NamedTuple):
    bounds: jax.Array
    points: jax.Array
    nodes: jax.Array
    dest: jax.Array
    length: jax.Array
    center: jax.Array


def project(city, lon, lat):
    """Upstream Pygame metres use (south, east), referenced to the northwest corner."""
    west, south, east, north, height, width = AREA[city]
    return ((north - float(lat)) * height / (north - south), (float(lon) - west) * width / (east - west))


def lonlat(city, point):
    """Invert the original continuous projection, not the rounded policy boundaries."""
    west, south, east, north, height, width = AREA[city]
    y, x = map(float, point)
    return west + x * (east - west) / width, north - y * (north - south) / height


def read(city, moving=False, actions=20, lines=False):
    users, graph, pairs, clusters = checked(city)
    _, _, _, _, extent_south, extent_east = AREA[city]

    tree = ET.parse(graph)
    names = {k.get("id"): k.get("attr.name") for k in tree.findall("{*}key")}
    pos = {}
    for node in tree.iterfind(".//{*}node"):
        values = {names[item.get("key")]: item.text for item in node}
        pos[node.get("id")] = project(city, values["x"], values["y"])
    if lines:
        return np.array([(pos[i.get("source")], pos[i.get("target")]) for i in tree.iterfind(".//{*}edge")])
    distances = json.loads(pairs.read_text())
    index = {k: i for i, k in enumerate(distances)}
    nodes = np.array([pos[k] for k in distances])
    dest = []
    length = []
    for row in distances.values():
        near = sorted(row.items(), key=lambda x: x[1])[:actions]
        dest.append([index[k] for k, v in near])
        length.append([v for k, v in near])
    if moving:
        with users.open() as stream:
            groups = {}
            for r in csv.DictReader(stream):
                groups.setdefault(int(r["id"]), {})[int(r["timestamp"])] = project(
                    city, r["longitude"], r["latitude"]
                )
        tracks = np.array([[traj[t] for t in sorted(traj)] for traj in groups.values()])
        points = tracks.transpose(1, 0, 2)[:101]
        if len(points) != 101:
            raise ValueError("Missing time steps")
    else:
        data = np.loadtxt(clusters, delimiter=",", skiprows=1)
        if data.shape != (100, 6):
            raise ValueError(city)
        points = data[None, :, 2:4]
    bounds = np.round([extent_south, extent_east])
    center = np.square(nodes - bounds / 2).sum(1).argmin()
    return Map(
        j.array(bounds, dtype=j.float32),
        j.array(points, dtype=j.float32),
        j.array(nodes, dtype=j.float32),
        j.array(dest),
        j.array(length, dtype=j.float32),
        j.array(center),
    )
