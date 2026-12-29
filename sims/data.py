"""Ciao data preparation with strictly earlier user and neighbor histories."""

import io
import itertools
import json
import ssl
import zipfile
from collections import defaultdict, deque
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat

ROOT = Path("runs")
SOURCE = "https://www.cse.msu.edu/~tangjili/datasetcode/"
ARCHIVES = {
    "ciao.zip": "dee78c18b4a0843791e82b522f632a1166296e6048537b13b18c281a12e8f741",
    "ciao_with_rating_timestamp.zip": "e8110cc67b0eb1f2109846d56252b5f69a81cb129dfbbb2a7f78121ba7652e19",
}
INTERMEDIATE = "https://cacerts.digicert.com/GandiCert.crt"
ISSUER_SHA = "3337d4e4b4ef6a94f04915d2e86b1f8f47a3c83667da2519d9b95ae7270affe1"
CUTOFF = (1172732400, 1230793200)
CLASSES = 28
LENGTH = 16
NEIGHBORS = 5


def download():
    context = ssl.create_default_context()
    ROOT.mkdir(exist_ok=True)
    for name, expected in ARCHIVES.items():
        path = ROOT / name
        if not path.exists():
            try:
                with urlopen(SOURCE + name, timeout=90, context=context) as stream:
                    raw = stream.read()
            except OSError:
                # Some MSU servers omit an intermediate CA. Keep TLS verification enabled.
                with urlopen(INTERMEDIATE, timeout=30) as stream:
                    cert = stream.read()
                if sha256(cert).hexdigest() != ISSUER_SHA:
                    raise ValueError("Unexpected GandiCert intermediate")
                context.load_verify_locations(cadata=cert)
                with urlopen(SOURCE + name, timeout=90, context=context) as stream:
                    raw = stream.read()
            if sha256(raw).hexdigest() != expected:
                raise ValueError(f"Unexpected download {name}")
            path.with_suffix(".tmp").write_bytes(raw)
            path.with_suffix(".tmp").replace(path)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected archive {path}")
        print(name, expected)


def read():
    def array(folder, name, key):
        path = ROOT / (folder + ".zip")
        if sha256(path.read_bytes()).hexdigest() != ARCHIVES[path.name]:
            raise ValueError(f"Unexpected archive {path}")
        with zipfile.ZipFile(path) as f:
            return loadmat(io.BytesIO(f.read(f"{folder}/{name}.mat")))[key].astype(np.int32)

    timed = array("ciao_with_rating_timestamp", "rating_with_timestamp", "rating")
    plain = array("ciao", "rating", "rating")
    trust = array("ciao", "trustnetwork", "trustnetwork")

    def sorted_rows(x):
        return x[np.lexsort(x.T[::-1])]

    if not np.array_equal(sorted_rows(timed[:, :5]), sorted_rows(plain)):
        raise ValueError("Cannot align rating identities with trust network")
    if (
        timed.shape != (284086, 6)
        or trust.shape != (111781, 2)
        or not (1 <= timed[:, 2].min() <= timed[:, 2].max() <= CLASSES)
    ):
        raise ValueError("Unexpected Ciao dimensions")
    return timed[:, [0, 1, 2, 5]], trust


def build(events, trust):
    """Build two social channels. The co-review graph never consults trust links."""
    events = events[np.lexsort((events[:, 2], events[:, 1], events[:, 0], events[:, 3]))]
    ids = 1 + int(max(events[:, 0].max(), trust.max(initial=0)))
    outgoing = defaultdict(list)
    for src, dst in trust:
        if src != dst:
            outgoing[src].append(dst)
    readers = defaultdict(lambda: deque(maxlen=20))
    social = defaultdict(dict)
    history = np.zeros((ids, LENGTH), np.uint8)
    counts = np.zeros((ids, CLASSES), np.int32)
    latest = np.full(ids, -1, np.int64)
    seq = np.zeros((len(events), 1 + 2 * NEIGHBORS, LENGTH), np.uint8)
    profile = np.zeros((len(events), CLASSES), np.int32)
    labels = np.zeros(len(events), np.int32)
    timestamps = np.zeros(len(events), np.int32)
    boundaries = np.r_[0, 1 + np.flatnonzero(np.diff(events[:, 3])), len(events)]
    row = 0
    for lo, hi in itertools.pairwise(boundaries):
        # Generate every query first. Neither a target nor its friends see same-day ratings.
        today = events[lo:hi]
        for uid, _, category, t in today:
            if latest[uid] < 0:
                continue
            seq[row, 0] = history[uid]
            known = sorted((u for u in outgoing[uid] if latest[u] >= 0), key=lambda u: (-latest[u], u))
            peers = list(social[uid])[-NEIGHBORS:][::-1]
            for channel, users in enumerate((known, peers)):
                for rank, u in enumerate(users[:NEIGHBORS]):
                    seq[row, 1 + channel * NEIGHBORS + rank] = history[u]
            profile[row] = counts[uid]
            labels[row] = category - 1
            timestamps[row] = t
            row += 1
        for uid, item, category, t in today:
            history[uid, :-1] = history[uid, 1:]
            history[uid, -1] = category
            counts[uid, category - 1] += 1
            latest[uid] = t
            for peer in readers[item]:
                if peer != uid:
                    for a, b in ((uid, peer), (peer, uid)):
                        social[a].pop(b, None)
                        social[a][b] = None
                        if len(social[a]) > NEIGHBORS:
                            social[a].pop(next(iter(social[a])))
            readers[item].append(uid)
    return {
        "sequence": seq[:row],
        "profile": profile[:row],
        "label": labels[:row],
        "time": timestamps[:row],
    }


def bounds(stamps):
    a, b = np.searchsorted(stamps, CUTOFF, side="right")
    return {"train": slice(None, a), "validation": slice(a, b), "test": slice(b, None)}


def digest(data):
    h = sha256()
    for k in ("sequence", "profile", "label", "time"):
        h.update(data[k].tobytes())
    return h.hexdigest()


def prepare():
    events, trust = read()
    data = build(events, trust)
    np.savez(ROOT / "prefixes.npz", **data)
    stats = {
        "archives": ARCHIVES,
        "digest": digest(data),
        "events": len(events),
        "users": int(np.unique(events[:, 0]).size),
        "trust": len(trust),
        "cutoff": CUTOFF,
        "classes": CLASSES,
        "sequence_length": LENGTH,
    }
    for name, s in bounds(data["time"]).items():
        views = data["sequence"][s]
        stats[name] = {
            "targets": len(views),
            "trust_context": int(np.any(views[:, 1:6] > 0, axis=(1, 2)).sum()),
            "coreview_context": int(np.any(views[:, 6:] > 0, axis=(1, 2)).sum()),
        }
    (ROOT / "dataset.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


def arrays():
    with np.load(ROOT / "prefixes.npz", allow_pickle=False) as z:
        data = dict(z)
    if digest(data) != json.loads((ROOT / "dataset.json").read_text())["digest"]:
        raise ValueError("Unexpected local sequence data")
    return data


if __name__ == "__main__":
    download()
