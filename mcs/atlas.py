"""Shared, offline WGS84 basemap registration for SVG/canvas MCS replays."""

import base64
import hashlib
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).with_name("maps")
_INDEX = json.loads((ROOT / "index.json").read_text(encoding="utf-8"))
CREDIT = _INDEX["attribution"]
MAPS = _INDEX["maps"]


def covers(city, bounds):
    if bounds is None or city.lower() not in MAPS:
        return False
    (w, s), (e, n) = MAPS[city.lower()]["bounds"]
    (left, bottom), (right, top) = bounds
    return bool(w <= left < right <= e and s <= bottom < top <= n)


@lru_cache(maxsize=len(MAPS))
def data_uri(city):
    city = city.lower()
    meta = MAPS[city]
    payload = (ROOT / f"{city}.webp").read_bytes()
    if hashlib.sha256(payload).hexdigest() != meta["sha256"]:
        raise ValueError(f"Unexpected basemap data for {city}")
    return "data:image/webp;base64," + base64.b64encode(payload).decode("ascii")


def image_rect(city, bounds, x, y, width, height):
    """Image placement in a north-up viewport. Bounds are SW and NE (lon,lat)."""
    if not covers(city, bounds) or min(width, height) <= 0:
        raise ValueError(f"{city}: invalid viewport or coordinates outside the offline map")
    (w, s), (e, n) = MAPS[city.lower()]["bounds"]
    (left, bottom), (right, top) = bounds
    dx, dy = width / (right - left), height / (top - bottom)
    return x + (w - left) * dx, y + (top - n) * dy, (e - w) * dx, (n - s) * dy


def svg_image(city, bounds, x, y, width, height):
    """Clip the registered raster exactly to the task's own coordinate window."""
    a, b, u, v = image_rect(city, bounds, 0, 0, width, height)
    return (
        f'<svg x="{x}" y="{y}" width="{width}" height="{height}" overflow="hidden">'
        f'<image x="{a:.5f}" y="{b:.5f}" width="{u:.5f}" height="{v:.5f}" '
        f'preserveAspectRatio="none" href="{data_uri(city)}"/></svg>'
    )
