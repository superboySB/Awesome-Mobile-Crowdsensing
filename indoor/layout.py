"""Extract the indoor layout in native plate pixels, separately from legal moves."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_opening

from .data import FILES, REV, ROOT


def line(points, tolerance=1.6):
    """Keep measured corners while eliminating pixel staircases on long walls."""
    if len(points) < 3:
        return points
    a, b = np.array(points[0]), np.array(points[-1])
    dx, dy = b - a
    offsets = np.array(points) - a
    if dx == dy == 0:
        distance = np.linalg.norm(offsets, axis=1)
    else:
        distance = np.abs(offsets @ [-dy, dx]) / np.hypot(dx, dy)
    cut = distance.argmax()
    if distance[cut] <= tolerance:
        return [points[0], points[-1]]
    return line(points[: cut + 1], tolerance)[:-1] + line(points[cut:], tolerance)


def boundaries(mask):
    """Follow directed cell boundaries, preserving interior holes."""
    edges = {}
    for axis in (0, 1):
        outside = np.pad(mask, ((1, 1), (0, 0)) if not axis else ((0, 0), (1, 1)))
        change = np.diff(outside.astype(np.int8), axis=axis)
        for y, x in zip(*np.nonzero(change), strict=True):
            a, b = (int(x), int(y)), (int(x + 1 - axis), int(y + axis))
            if (change[y, x] == 1) == bool(axis):
                a, b = b, a
            edges.setdefault(a, []).append(b)
    while edges:
        start = next(iter(edges))
        points = [start]
        while True:
            a = points[-1]
            points.append(edges[a].pop())
            if not edges[a]:
                del edges[a]
            if points[-1] == start:
                break
        contour = line(points)
        if len(contour) >= 4:
            yield contour[:-1]


def plates():
    """Read cyan floor regions only. Text, AP IDs and the original rasters stay local."""
    result = []
    for source, digest in FILES.items():
        if not source.endswith(".png"):
            continue
        with Image.open(ROOT / Path(source).name) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
        mask = pixels[:, :, 1] - pixels[:, :, 0] > 16
        mask = binary_opening(binary_closing(mask, iterations=3), iterations=2)
        result.append(
            {
                "source": source,
                "sha256": digest,
                "size": list(mask.shape),
                "outlines": list(boundaries(mask)),
            }
        )
    return {
        "source_revision": REV,
        "axes": ["floor_index", "row_px", "column_px"],
        "floors": ["F3", "F4"],
        "outline_axes": ["column_px", "row_px"],
        "grid_px": 10,
        "plates": result,
    }
