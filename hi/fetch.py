"""Download and verify public hi-MADRL inputs. No Python from upstream is executed."""

import hashlib
import time
import urllib.request
from pathlib import Path

ROOT = Path("runs/maps")
BASE = "https://raw.githubusercontent.com/BIT-MCS/hi-MADRL/dc07fcf6691cec271c7db9b0311433de70756a22/source_code/"
CITIES = {"NCSU": (33, "drive"), "purdue": (59, "drive_service")}
HASH = dict(line.split() for line in Path(__file__).with_name("assets.txt").read_text().splitlines())


def files(city):
    n, mode = CITIES[city]
    return (
        f"data/{city}/{n}_users.csv",
        f"data/{city}/{mode}/map.graphml",
        f"data/{city}/{mode}/pair_dis_dict_grid200.json",
        f"src/envs/roadmap_env/setting/{city}/{city}100cluster/human.csv",
    )


def checked(city, download=False):
    paths = []
    for name in files(city):
        path = ROOT / city / Path(name).name
        if not path.exists() and download:
            path.parent.mkdir(parents=True, exist_ok=True)
            for i in range(5):
                try:
                    body = urllib.request.urlopen(BASE + name, timeout=30).read()
                    break
                except OSError:
                    if i == 4:
                        raise
                    time.sleep(2)
            if hashlib.sha256(body).hexdigest() != HASH[name]:
                raise ValueError(name)
            path.write_bytes(body)
        if hashlib.sha256(path.read_bytes()).hexdigest() != HASH[name]:
            raise ValueError(name)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for city in CITIES:
        print(checked(city, True))
