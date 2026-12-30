"""Diagnose packet order using independent per-aircraft clocks in recorded slots."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from .env import DT, MOVE


def inversions(data):
    """List same-queue packets whose start time precedes an earlier FIFO debit.

    The replay stores 0.1 m aircraft positions. Snap each recorded displacement
    to a legal movement and integrate from the starting position to avoid drift.
    The site coordinates are rounded to 0.01 m, so times are approximate.
    """
    aircraft = np.array(data["frames"][0]["points"], dtype=np.float32)
    points = np.asarray(data["nodes"])
    rows = []
    for old, new in pairwise(data["frames"]):
        displacement = np.asarray(new["points"]) - old["points"]
        command = np.linalg.norm(displacement[:, None] - MOVE, axis=-1).argmin(1)
        aircraft += MOVE[command]
        np.testing.assert_allclose(aircraft, new["points"], atol=0.051)
        clock = np.linalg.norm(MOVE[command], axis=-1).astype(float) / 20
        last = {}
        for uid, site, n in new["links"]:
            d2 = np.sum((aircraft[uid] - points[site]) ** 2)
            angle = np.arctan2(100, np.sqrt(d2))
            loss = 54.05 + 10 * np.log10(d2 + 10000) - 19.9 / (1 + 4.88 * np.exp(-0.43 * (angle - 4.88)))
            seconds = 1 / (20 * np.log2(1 + 10 ** ((94 - loss) / 10)))
            if site in last:
                prev, end = last[site]
                if clock[uid] < end:
                    rows.append(
                        (new["step"], site, prev, round(float(end), 3), uid, round(float(clock[uid]), 3))
                    )
            last[site] = (uid, clock[uid] + (n - 1) * seconds)
            clock[uid] += n * seconds
            if clock[uid] > DT + 0.01:
                raise ValueError(f"Slot overrun at step {new['step']}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path, nargs="?", default=Path("showcase/trace.json"))
    print("step,queue,earlier_uav,last_start_s,later_uav,first_start_s")
    for row in inversions(json.loads(parser.parse_args().trace.read_text())):
        print(*row, sep=",")
