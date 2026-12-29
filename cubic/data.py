"""Fetch the selected public assets, verify digests, and read inert geometry literals."""

import hashlib
import pickletools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np

REVISION = "7bc426c4646e0e680d9b8619f0bdce347d0e2df5"
ROOT = Path("runs/data")
URL = f"https://raw.githubusercontent.com/BIT-MCS/human_drone_SC/{REVISION}/code/environment/"
FILES = {
    name: digest
    for digest, name in (
        row.split() for row in Path(__file__).with_name("sha256.txt").read_text().splitlines()
    )
}
# Field size and south-west origin from environment/{KAIST,NCSU}/conf.py.
CITIES = {
    "KAIST": (
        (1398.7771125501713, 1321.4651750377916),
        (
            1395 + (127.355114 - 127.379589) * 89470.20036776649,
            997 + (36.364889 - 36.374767) * 111122.19769907878,
        ),
    ),
    "NCSU": (
        (2028.7039022791, 1790.1786049308),
        (
            -180 + (-78.687777 + 78.675481) * 90148.59146281201,
            935 + (35.775175 - 35.780790) * 111122.19769907878,
        ),
    ),
}


def verify(name, fetch=False):
    path = ROOT / name
    if fetch and not path.exists():
        with urlopen(URL + name, timeout=60) as stream:
            data = stream.read(1_000_000)
        if hashlib.sha256(data).hexdigest() != FILES[name]:
            raise ValueError(f"Unexpected upstream content: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f"Missing or mismatched file {path}, check it and run ./human-drone fetch")
    return path


def literals(path):
    """Read floats and keys from pinned scalar object NPYs without unpickling.

    In both maps the coordinate dictionary stores each entry as a Unicode
    key followed by pairs of float literals. The station-set NPY stores six
    Unicode names after the set marker. Never resolve globals or call reducers.
    """
    with path.open("rb") as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError(path)
        shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        if shape or not dtype.hasobject:
            raise ValueError(path)
        fields = {}
        active = False
        for opcode, value, _ in pickletools.genops(f):
            if opcode.name == "EMPTY_DICT" or (opcode.name == "GLOBAL" and value == "__builtin__ set"):
                active = True
            elif active and opcode.name == "BINUNICODE" and value != "p":
                key = value
                fields[key] = []
            elif active and opcode.name == "BINFLOAT":
                fields[key].append(value)
        return fields


def load(city):
    size, offset = CITIES[city]

    def geometry(name):
        return literals(verify(f"{city}/{name}.npy"))

    def numeric(name):
        return np.load(verify(f"{city}/{name}.npy"), allow_pickle=False)

    points = np.array(list(geometry("poi_dict").values())) - offset
    sites = geometry("charge_station_dict")
    stations = np.array([sites[k] for k in geometry("charge_station_set")]) - offset
    polygons = [np.array(v).reshape(-1, 2) - offset for v in geometry("block_dict").values()]
    visits = numeric("peo_visit_poi_time")
    demand = numeric("init_poi_value").ravel()
    people = numeric("peo_pos_value")[..., :2]
    if (
        stations.shape != (6, 2)
        or points.shape != (len(demand), 2)
        or visits.shape != (100, len(demand))
        or any(len(p) < 3 for p in polygons)
    ):
        raise ValueError("Geometry does not match source layout")
    return np.array(size), points, stations, polygons, demand, people, visits, numeric("blk_hr_grid_range")


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda f: verify(f, True), FILES))
    for city in CITIES:
        size, poi, station, polys, value, human, visits, _ = load(city)
        print(
            city,
            "PoIs",
            len(poi),
            "polygons",
            len(polys),
            "stations",
            len(station),
            "people",
            human.shape[1],
        )
