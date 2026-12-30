"""Rebuild the routed San Francisco extract from DataSF 3psu-pn9h (PDDL 1.0)."""

import argparse
import csv
import gzip
import hashlib
import io
from itertools import pairwise
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SOURCE_SHA256 = "c062ee0a116861b1bafec3c1200e6e4d86fb58f5e5d13c1e4c2201eb6592f685"
FIELDS = ["cnn", "f_node_cnn", "t_node_cnn", "streetname", "oneway", "classcode", "layer", "line"]
BOUNDS = np.array([[-122.4620, 37.7441], [-122.3829, 37.8137]])
EXTENT = np.array([6951.0, 7734.0])
MAX_STEP = 8 * 15  # m
TOLERANCE = 2.0  # m


def geometry(row):
    wkt = row["line"]
    if not wkt.startswith("LINESTRING (") or not wkt.endswith(")"):
        raise ValueError(f"Expected a LineString at CNN {row['cnn']}")
    return np.array([p.split() for p in wkt.removeprefix("LINESTRING (")[:-1].split(",")], float)


def download():
    """Read one complete, ordered response. Exclude the daily refresh timestamp from the digest."""
    query = {"$select": ",".join(FIELDS), "$where": "active=true", "$order": "cnn", "$limit": 50000}
    with urlopen("https://data.sf.gov/resource/3psu-pn9h.csv?" + urlencode(query), timeout=90) as response:
        rows = list(csv.DictReader(io.TextIOWrapper(response, encoding="utf-8")))
    if len(rows) >= query["$limit"]:
        raise ValueError("Possible truncation of DataSF street data")
    buf = io.StringIO()
    table = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    table.writeheader()
    for row in sorted(rows, key=lambda r: int(r["cnn"])):
        if row["layer"] != "STREETS" or row["classcode"] not in {"2", "3", "4", "5"}:
            continue
        points = geometry(row)
        if np.all((points >= BOUNDS[0]) & (points <= BOUNDS[1])):
            table.writerow(row)
    return buf.getvalue().encode()


def simplify(points):
    """Douglas–Peucker with distance to the finite chord, including closed streets."""
    if len(points) == 2:
        return list(points)
    delta = points[-1] - points[0]
    offset = points - points[0]
    t = np.clip((offset @ delta) / max(delta @ delta, 1e-12), 0, 1)
    error = np.linalg.norm(offset - t[:, None] * delta, axis=1)
    index = error.argmax()
    if error[index] <= TOLERANCE:
        return [points[0], points[-1]]
    return simplify(points[: index + 1])[:-1] + simplify(points[index:])


def graph(source):
    """Only shared municipal intersection IDs create junctions. Never merge nearby roads."""
    digest = hashlib.sha256(source).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"DataSF street snapshot differs ({digest}). Use the bundled streets.csv.gz.")
    nodes, junction, index, edges = [], [], {}, set()

    def vertex(point, key=0):
        if key in index:
            i = index[key]
            if np.linalg.norm(nodes[i] - point) > 0.25:
                raise ValueError(f"Conflicting endpoints for intersection {key}")
            return i
        i = len(nodes)
        if key:
            index[key] = i
        nodes.append(point)
        junction.append(key)
        return i

    for row in csv.DictReader(io.StringIO(source.decode())):
        points = (geometry(row) - BOUNDS[0]) * (EXTENT / np.ptp(BOUNDS, axis=0))
        if row["cnn"] == "6673000":  # Hardie Pl is digitized from Kearny St to the dead end.
            points = points[::-1]
        a = vertex(points[0], int(float(row["f_node_cnn"])))
        b = vertex(points[-1], int(float(row["t_node_cnn"])))
        points[0], points[-1] = nodes[a], nodes[b]
        shape = simplify(points)
        current = a
        for k, (start, end) in enumerate(pairwise(shape), start=1):
            n = max(1, int(np.ceil(np.linalg.norm(end - start) / MAX_STEP)))
            for i in range(1, n + 1):
                point = start + (end - start) * (i / n)
                nxt = b if i == n and k == len(shape) - 1 else vertex(point)
                if row["oneway"] in {"B", "F"}:
                    edges.add((current, nxt))
                if row["oneway"] in {"B", "T"}:
                    edges.add((nxt, current))
                current = nxt

    edges = np.array(sorted(edges), np.int32)
    adj = csr_matrix((np.ones(len(edges)), edges.T), shape=(len(nodes),) * 2)
    _, label = connected_components(adj, directed=True, connection="strong")
    keep = label == np.bincount(label).argmax()
    remap = np.cumsum(keep, dtype=np.int32) - 1
    edges = remap[edges[keep[edges].all(axis=1)]]
    return {
        "nodes": np.asarray(nodes, np.float32)[keep],
        "edges": edges,
        "junction": np.asarray(junction, np.int32)[keep],
        "bounds": BOUNDS,
        "extent": EXTENT,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--download", action="store_true", help="Check today's live dataset against the snapshot"
    )
    args = parser.parse_args()
    archive = Path(__file__).with_name("streets.csv.gz")
    data = download() if args.download else gzip.decompress(archive.read_bytes())
    tables = graph(data)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.download:
        (args.out / archive.name).write_bytes(gzip.compress(data, mtime=0))
    path = args.out / "streets.npz"
    np.savez_compressed(path, **tables)
    print(f"{len(tables['nodes'])} vertices, {len(tables['edges'])} directed edges")
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path)


if __name__ == "__main__":
    main()
