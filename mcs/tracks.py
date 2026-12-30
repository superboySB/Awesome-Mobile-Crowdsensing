"""Batch operations for regular MCS tracks, before and after the JAX rollout.

Coordinates are [time, entity, east/north] in metres. Keep original source
IDs and Unix times on the host. Only the dense positions enter World.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np


class Tracks(NamedTuple):
    ids: np.ndarray
    timestamps: np.ndarray
    xy: np.ndarray

    def distance_m(self):
        """Distance per entity between consecutive fixes, shape [T-1, N]."""
        return np.linalg.norm(np.diff(self.xy, axis=0), axis=-1)

    def speed_mps(self):
        return self.distance_m() / np.diff(self.timestamps)[:, None]


def read_tracks(path: str | Path) -> Tracks:
    """Sort by timestamp then source ID. Reject duplicates and missing fixes."""
    path = Path(path)
    with path.open() as stream:
        header = stream.readline().strip().split(",")
        cols = [header.index(k) for k in ("id", "timestamp", "x_distance", "y_distance")]
        rows = np.loadtxt(stream, delimiter=",", usecols=cols, ndmin=2)
    if not rows.size or not np.isfinite(rows).all():
        raise ValueError(f"Empty or non-finite trajectory data in {path}")
    rows = rows[np.lexsort((rows[:, 0], rows[:, 1]))]
    ids = np.unique(rows[:, 0])
    times = np.unique(rows[:, 1])
    if (
        len(rows) != len(ids) * len(times)
        or not np.all(np.diff(times) == 15)
        or not np.array_equal(rows[:, 0], np.tile(ids, len(times)))
        or not np.array_equal(rows[:, 1], np.repeat(times, len(ids)))
    ):
        raise ValueError(f"Expected exactly one record per id every 15 seconds in {path}")
    return Tracks(ids, times, rows[:, 2:].reshape(len(times), len(ids), 2))


def wgs84(xy, bounds, extent):
    """Map the task's local frame to lon/lat, including batches and lines."""
    lo, hi = np.asarray(bounds, float)
    scale = (hi - lo) / np.asarray(extent, float)
    return lo + np.asarray(xy, float) * scale


def visible_intervals(mask):
    """Half-open intervals for one entity. Never connect across disappearance."""
    changes = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, bool), False]))
    return changes.reshape(-1, 2)
