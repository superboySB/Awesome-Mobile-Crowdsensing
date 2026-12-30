"""Build next-day queries from the public Gowalla event log without publishing user paths."""

import gzip
import shutil
import urllib.request
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from mcs.train import digest, write_json

URL = "https://snap.stanford.edu/data/loc-gowalla_totalCheckins.txt.gz"
SHA = "c1c3e19effba649b6c89aeab3c1f9459fad88cfdc2b460fc70fd54e295d83ea0"
FILE = Path("runs/checkins.gz")
CUTOFF = ("2010-09-01", "2010-10-01")
N = 1024
SIDE = 64
LENGTH = 50
BOUNDS = ((17.8136, 59.2238), (18.3186, 59.4822))


def read(path):
    users = defaultdict(list)
    zone = ZoneInfo("Europe/Stockholm")
    (west, south), (east, north) = BOUNDS
    with gzip.open(path) as stream:
        for line in stream:
            uid, stamp, la, lo, pid = line.split()
            if not (south <= float(la) <= north and west <= float(lo) <= east):
                continue
            t = datetime.fromisoformat(stamp.decode()).astimezone(zone)
            x = int((float(lo) - west) * SIDE / (east - west))
            y = int((north - float(la)) * SIDE / (north - south))
            cell = min(y, SIDE - 1) * SIDE + min(x, SIDE - 1)
            users[uid].append((t.date().isoformat(), t.hour, t.minute, int(pid), cell))
    return users


def prepare(users):
    counts = Counter()
    grid = defaultdict(Counter)
    for seq in users.values():
        for day, hr, minute, pid, cell in seq:
            if day < CUTOFF[0]:
                counts[pid] += 1
                grid[pid][cell] += 1
    vocab = {k: i + 1 for i, (k, _) in enumerate(counts.most_common(N))}
    cells = np.zeros(N + 1, np.int32)
    freq = np.zeros(N + 1, np.float32)
    for k, i in vocab.items():
        cells[i] = grid[k].most_common(1)[0][0]
        freq[i] = counts[k]
    rows = []
    for seq in users.values():
        days = defaultdict(list)
        for day, hr, minute, pid, cell in sorted(seq):
            days[day].append((vocab.get(pid, pid + N + 1), cell, hr))
        if len(days) < 8:
            continue
        history = []
        frames = []
        firsts = []
        for day, visits in days.items():
            ordinal = date.fromisoformat(day).toordinal()
            if len(frames) >= 7:
                pid, cell, hr = visits[0]
                events = np.zeros((LENGTH, 3), np.int32)
                seen = history[-LENGTH:]
                events[-len(seen) :] = seen
                window = np.stack(frames[-7:])
                part = int(day >= CUTOFF[0]) + int(day >= CUTOFF[1])
                rows.append(
                    (
                        events,
                        len(seen),
                        window,
                        hr,
                        pid,
                        cell,
                        part,
                        np.array(firsts[-7:], np.int32),
                        ordinal,
                    )
                )
            firsts.append((*visits[0], ordinal))
            history.extend(visits)
            frame = np.full(16, -1, np.int16)
            for i, (_, cell, hr) in enumerate(visits[-16:]):
                frame[i] = cell * 6 + hr // 4
            frames.append(frame)
    hist, size, frames, hour, place, cell, part, firsts, ordinal = map(np.asarray, zip(*rows))
    return {
        "hist": hist,
        "size": size,
        "days": frames,
        "hour": hour,
        "place": place,
        "cell": cell,
        "part": part,
        "centers": cells,
        "freq": freq,
        "firsts": firsts,
        "ordinal": ordinal,
    }


def report(data):
    return [
        {
            "count": int((data["part"] == i).sum()),
            "in_vocab": float(np.mean(data["place"][data["part"] == i] <= N)),
        }
        for i in range(3)
    ]


if __name__ == "__main__":
    if not FILE.exists():
        temp = FILE.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=100) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if digest(temp) != SHA:
            raise ValueError("checksum mismatch")
        temp.replace(FILE)
    if digest(FILE) != SHA:
        raise ValueError("checksum mismatch")
    data = prepare(read(FILE))
    np.savez_compressed("runs/stockholm.npz", **data)
    print(report(data))
    write_json("runs/counts.json", report(data))
