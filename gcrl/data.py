"""Pinned raw traces, ordered by simulation time and participant number."""

import csv
import io
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

SHA = "c44258f78d94bd73e0539745d4ff4f3d8ee55b75"
URL = f"https://raw.githubusercontent.com/BIT-MCS/GCRL-min-AoI/{SHA}/envs/crowd_sim/dataset/"
ROOT = Path("runs/traces")
SPLITS = {"train": (0, 72), "validation": (72, 96), "test": (96, 120), "full": (0, 120)}


@dataclass(frozen=True)
class Site:
    folder: str
    users: int
    extent: tuple[int, int]
    stride: int
    ranges: tuple[float, ...]
    checksum: str

    def source(self):
        return f"{URL}{self.folder}/{self.users}%20users.csv"

    def radius(self, mcl):
        return dict(zip([115, 117, 119, 121, 123], self.ranges))[mcl]


SITES = {
    "purdue": Site(
        "purdue",
        59,
        (200, 120),
        30,
        (15, 23.2, 32.4, 45.4, 60.5),
        "6472f130e561b6b79ebd6a133db61e88c207215123841f7b9b84068df0a636a8",
    ),
    "kaist": Site(
        "KAIST",
        92,
        (2340, 1960),
        300,
        (145, 220, 315, 435, 600),
        "29426921ff87f0ec2134e254e3f5be9ef7061729addd53fa968069af26f1b986",
    ),
    "ncsu": Site(
        "NCSU",
        33,
        (3600, 2450),
        300,
        (145, 220, 315, 435, 600),
        "16a94196f8439b4d6a947d181528c16174e07e0a425a78c5633339c8d147ad01",
    ),
}


def parse(raw, site):
    rows = csv.DictReader(io.StringIO(raw.decode("utf8")))
    xy = np.full((121, site.users, 2), np.nan, np.float32)
    for r in rows:
        t, extra = divmod(int(r["timestamp"]) - 1519894800, 15)
        i = int(r["id"])
        if extra or not (0 <= t < 121 and 0 <= i < site.users) or np.isfinite(xy[t, i]).any():
            raise ValueError("Invalid or duplicate time/user pair")
        xy[t, i] = float(r["x"]), float(r["y"])
    if not np.all(np.isfinite(xy)) or np.any(xy < 0) or np.any(xy > site.extent):
        raise ValueError("Incomplete or out-of-bounds trajectory")
    return xy


def traces(site, split="full", root=ROOT, download=False):
    path = root / f"{site.folder}.csv"
    if download and not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        with urlopen(site.source(), timeout=60) as stream:
            raw = stream.read()
    else:
        raw = path.read_bytes()
    if sha256(raw).hexdigest() != site.checksum:
        raise ValueError(f"Incorrect SHA256 for {path}")
    points = parse(raw, site)
    if download and not path.exists():
        path.with_suffix(".tmp").write_bytes(raw)
        path.with_suffix(".tmp").replace(path)
    first, last = SPLITS[split]
    return points[first : last + 1]


if __name__ == "__main__":
    for name, s in SITES.items():
        print(name, traces(s, download=True).shape, s.checksum)
