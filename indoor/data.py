"""Rebuild the released site2 grid from marked pixels and inert AP prediction bits."""

import hashlib
import pickletools
from collections import deque
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image

REV = "fea053a5547d99daa9673b7c22e0a7c8c79e6d9f"
URL = f"https://raw.githubusercontent.com/BIT-MCS/MADRL-PosVCS/{REV}/"
ROOT = Path("runs/data")
FILES = {
    "intermediate/data/F3_site2_predictdict.pkl": "bb0d3b142c64e97c337c50257a8025abf8bc746aa0e36a56e86a1262be9cb3ba",
    "prepare_data/output/mod_floorplan/site2/F3_POI_on_grid.png": "46f6fb194507f9781afaf26b13fc7e9eb203c784d785f87c0efcc7131e0dd807",
    "intermediate/data/F4_site2_predictdict.pkl": "30dc72fc767211aca1978f7160c9b5d3ceece02e26b76ac0df6a35e6c6e77b79",
    "prepare_data/output/mod_floorplan/site2/F4_POI_on_grid.png": "75860a7ee30597f18e0cfebd19f3efeb4b98eccc2a210424cb5125d3d98135b2",
}

# Published hand-checked graph corrections, in row/column order.
SHAFTS = np.array(
    [[(620, 350), (330, 470), (650, 530), (380, 350), (460, 310), (630, c)] for c in (270, 190)]
)
BRIDGES = (
    ((490, 430), (450, 470)),
    ((540, 540), (570, 510)),
    ((490, 660), (460, 680)),
    ((320, 460), (290, 480)),
    ((740, 210), (730, 250)),
    ((660, 320), (630, 340)),
    ((480, 580), (440, 610)),
)


def verify(fetch=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    for remote, expected in FILES.items():
        target = ROOT / Path(remote).name
        if fetch and not target.exists():
            with urlopen(URL + remote, timeout=60) as response:
                data = response.read(500000)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected source content {remote}")
            target.write_bytes(data)
        if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Check {target} and run ./posvcs fetch")


def counts(path, n):
    """Whitelist literals only. Discard AP names and never reconstruct Python objects."""
    allowed = {
        "PROTO",
        "FRAME",
        "MEMOIZE",
        "EMPTY_DICT",
        "MARK",
        "SHORT_BINUNICODE",
        "EMPTY_LIST",
        "BININT1",
        "APPENDS",
        "SETITEMS",
        "STOP",
    }
    total = np.zeros(n, np.int32)
    i = rows = 0
    for op, value, _ in pickletools.genops(path.read_bytes()):
        if op.name not in allowed:
            raise ValueError("Expected a dictionary of literal binary vectors")
        if op.name == "BININT1":
            if value not in (0, 1) or i >= n:
                raise ValueError("Unexpected AP value")
            total[i] += value
            i += 1
        elif op.name == "APPENDS":
            if i != n:
                raise ValueError("Unexpected prediction length")
            i = 0
            rows += 1
    if i or rows != 100:
        raise ValueError("Expected exactly 100 AP rows")
    return total


def floor(name):
    img = np.asarray(Image.open(ROOT / f"{name}_POI_on_grid.png").convert("RGB"))
    blue = np.argwhere((img == [0, 0, 255]).all(-1))
    red = np.argwhere((img == [255, 0, 0]).all(-1))
    pos = np.vstack([blue, red])
    amount = counts(ROOT / f"{name}_site2_predictdict.pkl", len(pos))[len(blue) :]
    return pos, red, amount


def load():
    verify()
    nodes = []
    targets = []
    sizes = []
    for z, name in enumerate(("F3", "F4")):
        pos, red, amount = floor(name)
        nodes.extend((z, int(x), int(y)) for x, y in pos)
        targets.extend((z, int(x), int(y)) for x, y in red)
        sizes.extend(amount)
    return (
        np.array(nodes, np.int32),
        np.array(targets, np.int32),
        np.array(sizes, np.float32),
        *graph(nodes, targets),
    )


def graph(nodes, targets):
    """Build exactly the same action table from verified pixels or a recorded node list."""
    ids = {node: i for i, node in enumerate(nodes)}
    poi = {node: i for i, node in enumerate(targets)}
    pad = len(targets)
    jump = np.full((len(nodes), 28), -1, np.int32)
    served = np.full((len(nodes), 28, 3), pad, np.int32)
    lift = np.full(len(nodes), -1, np.int32)
    for i, (z, x, y) in enumerate(nodes):
        for a in range(25):
            dx, dy = a // 5 - 2, a % 5 - 2
            nxt = (z, x + 10 * dx, y + 10 * dy)
            if nxt not in ids:
                continue
            jump[i, a] = ids[nxt]
            # Preserve the asymmetric upstream sampling loop: an axial move does not gather.
            k = 0
            for u in range(abs(dx)):
                for v in range(u, abs(dy)):
                    slot = (z, x + 10 * u * np.sign(dx), y + 10 * v * np.sign(dy))
                    if slot in poi:
                        served[i, a, k] = poi[slot]
                        k += 1
        for k, (xx, yy) in enumerate(SHAFTS[z]):
            if -20 <= x - xx < 20 and -20 <= y - yy < 20:
                lift[i] = k
                jump[i, 26 - z] = ids[(1 - z, *SHAFTS[1 - z, k])]
                served[i, 26 - z, 0] = poi.get(nodes[i], pad)
    for z in (0, 1):
        for a, b in BRIDGES:
            for u, v in ((a, b), (b, a)):
                i = ids[(z, *u)]
                jump[i, 27] = ids[(z, *v)]
                served[i, 27, 0] = poi.get(nodes[i], pad)
    return jump, served, lift, ids[(0, 580, 600)]


def distances(jump, served, n):
    """Number of moves until a legal collecting edge starts. Use reverse BFS."""
    sources = [set() for _ in range(n)]
    reverse = [set() for _ in jump]
    for i, actions in enumerate(jump):
        for a, dest in enumerate(actions):
            if dest < 0:
                continue
            reverse[dest].add(i)
            for p in served[i, a]:
                if p < n:
                    sources[p].add(i)
    result = np.full((n, len(jump)), 999, np.int32)
    for d, starts in zip(result, sources):
        d[list(starts)] = 0
        queue = deque(starts)
        while queue:
            i = queue.popleft()
            for parent in reverse[i]:
                if d[parent] > d[i] + 1:
                    d[parent] = d[i] + 1
                    queue.append(parent)
    return result.T


if __name__ == "__main__":
    verify(fetch=True)
    nodes, targets, sizes, jump, served, lift, start = load()
    for f in (0, 1):
        sel = targets[:, 0] == f
        print(
            "F" + str(f + 3),
            int(sum(nodes[:, 0] == f)),
            "nodes",
            int(sum(sel)),
            "targets",
            int(sizes[sel].sum()),
            "fingerprints",
        )
    d = distances(jump, served, len(targets))
    print("Unserviceable targets", int((d[start] == 999).sum()))
