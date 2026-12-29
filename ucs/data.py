"""Download pinned upstream data only. Never execute the upstream configuration."""

import ast
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np

REVISION = "ca57bb8b50c417a14634fad6aaf992cf07aa5ab2"
URL = f"https://raw.githubusercontent.com/BIT-MCS/DRL-UCS-AoI-Threshold/{REVISION}/DRL_UCS_AoI/adept/env/env_ucs/util"
CITIES = {"bj": "Beijing", "sf": "Sanfrancisco"}
FILES = ("arrival.npy", "poi_location.npy", "poi_weights.npy", "env_config.py")
SHA = {
    "bj": (
        "97ff3e3a8dd26df0a72fcac699e1f8e1a6ac297c1eae5cb64e7ab3da8a44befc",
        "c058bc3d990959f07010e482b7877d3e0fe188c49cbd2da2db955e891f869b58",
        "0a06c6db61700a50be4388a45399928f7d1ef51db548ec5425344eecb21b85a9",
        "15ed4793cdd9608e076863348f317b0c8bbe96039c7470387bfb3f42785dc683",
    ),
    "sf": (
        "1ad7b028cc17b014234e92b99d00e926a1599ed43e89925549df50a6646e768a",
        "edb2b1aedaf92741c90f3fb1f178435f8792c4272d4f8820ce283b347195a5f9",
        "0e681eee98e890f601e6dd7266fe0795ca3604d79bd5a905e732ef3217e0e69e",
        "b95ecf03521013b0a6f7375513c0949c94a977f20423d789fd61e953b2cb7348",
    ),
}


def files(city, fetch=False):
    folder = Path("runs/data") / CITIES[city]
    for name, digest in zip(FILES, SHA[city], strict=True):
        path = folder / name
        if fetch and not path.exists():
            folder.mkdir(exist_ok=True, parents=True)
            with urlopen(f"{URL}/{CITIES[city]}/{name}", timeout=60) as src:
                content = src.read(1_000_000)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Unexpected download: {path}")
            path.write_bytes(content)
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Missing or corrupt data: {path}. Check the file and run ./threshold fetch.")
    return folder


def load(city):
    folder = files(city)
    arrival, xy, weights = [np.load(folder / f, allow_pickle=False) for f in FILES[:3]]
    config = ast.literal_eval(ast.parse((folder / FILES[-1]).read_text()).body[0].value)
    if arrival.shape != (config["poi_num"], 240) or not np.isin(arrival, [0, 1]).all():
        raise ValueError("Invalid arrival table")
    return config, arrival, xy, weights


if __name__ == "__main__":
    for key in CITIES:
        print(files(key, fetch=True), "verified")
