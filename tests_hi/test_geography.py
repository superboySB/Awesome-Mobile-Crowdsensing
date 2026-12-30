"""WGS84 registration matches the upstream CSVs and the OSM routing graph."""

import csv
import itertools
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from hi import campus, fetch, maps, show, view
from mcs import atlas


@pytest.mark.parametrize("city", ["NCSU", "purdue"])
def test_northwest_origin_and_map_registration(city):
    w, s, e, n, height, width = maps.AREA[city]
    assert maps.project(city, w, n) == (0.0, 0.0)
    np.testing.assert_allclose(maps.project(city, e, s), (height, width))
    np.testing.assert_allclose(
        campus.xy(city, (height, width)), (campus.MAP_WIDTH, campus.dimensions(city)[0])
    )
    assert atlas.covers(city, ((w, s), (e, n)))
    users, graph, _, _ = fetch.checked(city)
    with users.open() as stream:
        row = next(csv.DictReader(stream))
    user = maps.read(city, moving=True).points[0, 0]
    np.testing.assert_allclose(
        maps.lonlat(city, user), (float(row["longitude"]), float(row["latitude"])), atol=2e-8, rtol=0
    )
    tree = ET.parse(graph)
    names = {key.get("id"): key.get("attr.name") for key in tree.findall("{*}key")}
    positions = {}
    for node in tree.iterfind(".//{*}node"):
        fields = {names[item.get("key")]: item.text for item in node}
        positions[node.get("id")] = [float(fields["x"]), float(fields["y"])]
    pairs = list(json.loads(fetch.checked(city)[2].read_text()))
    np.testing.assert_allclose(
        view.wgs84(city, maps.read(city).nodes), [positions[i] for i in pairs], atol=2e-8, rtol=0
    )


def test_showcase_has_registered_turns_and_visible_credit():
    data = json.loads(Path("showcase/trace.json").read_text())
    show.audit(data)
    _, route = view.road_network(data["city"])
    frames = data["frames"]
    assert any(len(path) > 2 for frame in frames for path in frame["paths"])
    for old, new in itertools.pairwise(frames):
        for index, (a, b) in enumerate(zip(old["nodes"], new["nodes"], strict=True)):
            assert new["paths"][index] == view.rnd(route(a, b))
    svg = Path("showcase/preview.svg").read_text()
    tree = ET.fromstring(svg)
    raster = tree.find(".//{*}image")
    assert raster.get("href") == atlas.data_uri("ncsu")
    assert campus.CREDIT in svg
    assert "WGS84" in svg
    frames[1]["lonlat"][0].reverse()
    with pytest.raises(ValueError, match="Endpoint coordinates"):
        show.audit(data)
