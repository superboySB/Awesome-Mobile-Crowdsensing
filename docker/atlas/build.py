"""Build small offline maps. Fetch only the configured MCS windows."""

import argparse
import gzip
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from mapbox_vector_tile import decode
from PIL import Image, ImageDraw, ImageFont

WINDOWS = {
    # west, south, east, north, tile zoom, longest dimension
    "kaist": (127.347, 36.3592, 127.3714, 36.3798, 14, 2304),
    "ncsu": (-78.6995, 35.7646, -78.6622, 35.7919, 14, 2400),
    "purdue": (-86.9305, 40.4199, -86.9099, 40.4317, 14, 2048),
    "sf": (-122.463, 37.7431, -122.3819, 37.8147, 14, 3456),
    "stockholm": (17.81, 59.22, 18.322, 59.485, 11, 1920),
}
UA = "Awesome-Mobile-Crowdsensing/1.0 (+https://github.com/superboySB/Awesome-Mobile-Crowdsensing)"
PLANET = "https://tiles.openfreemap.org/planet"
SNAPSHOT = "20261227_080001_pt"
CREDIT = "OpenFreeMap · © OpenMapTiles · © OpenStreetMap contributors"


def tile(lon, lat, z):
    x = (lon + 180) * 2**z / 360
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) * 2**z / 2
    return int(x), int(y)


def download(url):
    for delay in (0, 2, 5):
        time.sleep(delay)
        try:
            with urlopen(
                Request(url, headers={"User-Agent": UA}), timeout=45
            ) as response:
                return response.read()
        except OSError:
            if delay == 5:
                raise


def fetch(key):
    path = Path("tiles") / SNAPSHOT / key
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(download(f"{PLANET}/{SNAPSHOT}/{key}"))
    return path


def sources(city):
    w, s, e, n, z, _ = WINDOWS[city]
    left, top = tile(w, n, z)
    right, bottom = tile(e, s, z)
    keys = [
        f"{z}/{i}/{j}.pbf"
        for i in range(left, right + 1)
        for j in range(top, bottom + 1)
    ]
    with ThreadPoolExecutor(3) as pool:
        tiles = dict(zip(keys, pool.map(fetch, keys)))
    print(city, len(tiles), sum(p.stat().st_size for p in tiles.values()), flush=True)
    return tiles


def layers(path):
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return decode(raw, default_options={"y_coord_down": True})


LAND = {
    "grass": "#c6e6c4",
    "wood": "#aad6b8",
    "forest": "#abd7b8",
    "scrub": "#c1ddba",
    "park": "#b6e4c2",
    "garden": "#bde2bc",
    "pitch": "#9bd7b6",
    "stadium": "#a6d7c2",
    "school": "#f6ead7",
    "university": "#f6eedc",
    "college": "#f5ebda",
    "commercial": "#f6e8e2",
    "retail": "#f6e4e1",
    "hospital": "#f9e0e1",
    "parking": "#e3e5e7",
    "industrial": "#e9e6e8",
    "cemetery": "#cce1c9",
    "beach": "#f6e6bc",
    "wetland": "#b6d9ce",
    "railway": "#e1dfdf",
}
ROADS = {
    "motorway": 19,
    "trunk": 16,
    "primary": 14,
    "secondary": 12,
    "tertiary": 10,
    "minor": 7,
    "service": 4,
    "track": 3,
    "rail": 3,
    "transit": 2,
    "path": 2,
}
SMOOTH = 2


def render(city):
    w, s, e, n, zoom, size = WINDOWS[city]
    ratio = (e - w) * math.cos(math.radians((n + s) / 2)) / (n - s)
    width, height = round(size * min(1, ratio)), round(size * min(1, 1 / ratio))
    W, H = width * SMOOTH, height * SMOOTH
    ppm = H / (111200 * (n - s))
    im = Image.new("RGB", (W, H), "#f0efea")
    pen = ImageDraw.Draw(im)
    tiles = sources(city)
    polygons, roads, labels = [], [], []
    for key, path in tiles.items():
        _, tx, ty = map(int, key[:-4].split("/"))
        for name, layer in layers(path).items():
            if name not in (
                "landuse",
                "landcover",
                "waterway",
                "water",
                "building",
                "transportation",
                "transportation_name",
                "place",
                "poi",
                "water_name",
            ):
                continue

            def project(point, tx=tx, ty=ty, extent=layer["extent"]):
                a, b = point
                lon = (tx + a / extent) * 360 / 2**zoom - 180
                lat = math.degrees(
                    math.atan(
                        math.sinh(math.pi * (1 - 2 * (ty + b / extent) / 2**zoom))
                    )
                )
                return round((lon - w) / (e - w) * W), round((n - lat) / (n - s) * H)

            for feature in layer["features"]:
                props, g = feature["properties"], feature["geometry"]
                kind = props.get("class")
                text = props.get("name:en") or props.get("name")
                typ = g["type"].removeprefix("Multi")
                parts = (
                    g["coordinates"]
                    if g["type"].startswith("Multi")
                    else [g["coordinates"]]
                )
                for part in parts:
                    if typ == "Polygon":
                        if name in ("landuse", "landcover") and kind in LAND:
                            polygons.append(
                                (
                                    0 if name == "landuse" else 1,
                                    LAND[kind],
                                    list(map(project, part[0])),
                                )
                            )
                        elif name in ("building", "water"):
                            polygons.append(
                                (
                                    3 if name == "building" else 2,
                                    "#d8d1c6" if name == "building" else "#98d5ed",
                                    list(map(project, part[0])),
                                )
                            )
                    elif typ == "LineString":
                        points = list(map(project, part))
                        if name == "waterway":
                            roads.append((0, 5, "#98d5ed", points))
                        if (
                            name == "transportation"
                            and kind in ROADS
                            and props.get("brunnel") != "tunnel"
                        ):
                            metres = ROADS[kind]
                            color = (
                                "#f5cd82"
                                if metres >= 12
                                else "#ffe3a9"
                                if metres >= 10
                                else "#fff"
                                if metres >= 4
                                else "#b5b4b3"
                                if kind == "rail"
                                else "#fcfaf3"
                            )
                            roads.append((metres, metres, color, points))
                        if (
                            name == "transportation_name"
                            and text
                            and ROADS.get(kind, 0) >= 7
                        ):
                            a, b = points[0], points[-1]
                            if math.dist(a, b) > W * 0.06:
                                angle = math.degrees(
                                    math.atan2(a[1] - b[1], b[0] - a[0])
                                )
                                labels.append(
                                    (
                                        30 - ROADS[kind],
                                        text,
                                        points[len(points) // 2]
                                        if len(points) > 2
                                        else ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2),
                                        (angle + 90) % 180 - 90,
                                    )
                                )
                    elif typ == "Point" and text:
                        if name == "place":
                            labels.append((0, text, project(part), 0))
                        elif name == "water_name" or kind in (
                            "university",
                            "college",
                            "stadium",
                            "library",
                            "park",
                            "museum",
                            "school",
                            "hospital",
                            "garden",
                            "theatre",
                        ):
                            labels.append(
                                (
                                    1 if kind == "university" else 2,
                                    text,
                                    project(part),
                                    0,
                                )
                            )
    for priority, color, shape in sorted(polygons, key=lambda item: item[0]):
        if len(shape) >= 3:
            pen.polygon(shape, fill=color, outline="#c8bfb2" if priority == 3 else None)
    roads.sort(key=lambda item: item[0])
    for casing in (True, False):
        for rank, metres, color, line in roads:
            if len(line) < 2 or (casing and rank < 4):
                continue
            thickness = max(2, round(ppm * metres))
            pen.line(
                line,
                fill="#cfc9bc" if casing else color,
                width=thickness + SMOOTH * 2 * casing,
                joint="curve",
            )

    reserved, seen = [], set()
    fonts = [
        ImageFont.truetype(
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            round(max(W, H) / factor),
        )
        for factor in (44, 61, 78)
    ]
    for rank, text, (x, y), angle in sorted(labels):
        if text in seen or len(text) > 28 or not (0 < x < W and 0 < y < H):
            continue
        font = fonts[0 if rank == 0 else 1 if rank <= 2 else 2]
        space = font.size // 3
        bbox = font.getbbox(text)
        label = Image.new(
            "RGBA", (bbox[2] - bbox[0] + space * 2, bbox[3] - bbox[1] + space * 2)
        )
        ImageDraw.Draw(label).text(
            (space - bbox[0], space - bbox[1]),
            text,
            font=font,
            fill="#364f59" if rank <= 2 else "#63717b",
            stroke_width=max(2, font.size // 13),
            stroke_fill="white",
        )
        if angle:
            label = label.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
        l, t = x - label.width // 2, y - label.height // 2
        r, b = l + label.width, t + label.height
        if (
            l < 0
            or t < 0
            or r >= W
            or b >= H
            or any(
                l < right + space
                and r + space > left
                and t < bottom + space
                and b + space > top
                for left, top, right, bottom in reserved
            )
        ):
            continue
        im.paste(label, (l, t), label)
        reserved.append((l, t, r, b))
        seen.add(text)
    out = Path("maps") / f"{city}.webp"
    out.parent.mkdir(exist_ok=True)
    im.resize((width, height), Image.Resampling.LANCZOS).save(out, quality=91, method=6)
    print(city, width, height, len(seen), out.stat().st_size, flush=True)
    return {
        "bounds": [[w, s], [e, n]],
        "pixels": [width, height],
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "tiles": {
            k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in tiles.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--latest", action="store_true", help="opt into a newer OSM snapshot"
    )
    args = parser.parse_args()
    if args.latest:
        SNAPSHOT = (
            json.loads(download(PLANET))["tiles"][0].split("/planet/")[1].split("/")[0]
        )
    metadata = {
        "source": f"{PLANET}/{SNAPSHOT}/",
        "attribution": CREDIT,
        "maps": {city: render(city) for city in WINDOWS},
    }
    Path("maps/index.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    )
