"""Verify that the displayed floor geometry and the discrete action table agree."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from indoor import data, layout, scene, showcase


def payload():
    return json.loads(Path("showcase/trace.json").read_text())


def test_reference_plates_match_verified_input_pixels():
    d = payload()
    data.verify()
    # JSON converts the coordinate tuples to lists.
    assert json.loads(json.dumps(layout.plates())) == d["layout"]
    nodes, sites, *_ = data.load()
    np.testing.assert_array_equal(nodes, d["nodes"])
    np.testing.assert_array_equal(sites, d["poi"])
    assert d["layout"]["axes"] == ["floor_index", "row_px", "column_px"]
    for z, plate in enumerate(d["layout"]["plates"]):
        h, w = plate["size"]
        assert plate["source"].endswith(f"F{z + 3}_POI_on_grid.png")
        assert plate["outlines"]
        for poly in plate["outlines"]:
            assert all(0 <= x <= w and 0 <= y <= h for x, y in poly)
        assert all(r % 10 == c % 10 == 0 for i, r, c in d["nodes"] if z == i)


def test_svg_represents_reciprocal_moves_and_crossings():
    d = payload()
    nodes = list(map(tuple, d["nodes"]))
    jumps, _, _, _ = data.graph(nodes, list(map(tuple, d["poi"])))
    for z in (0, 1):
        svg = ET.fromstring(scene.floor_svg(d, z))
        mesh = svg.find(".//g[@class='mesh']/path").get("d")
        expected = []
        for i, (floor, y, x) in enumerate(nodes):
            if floor != z:
                continue
            for dest in jumps[i, :25]:
                if dest <= i:
                    continue
                _, v, u = nodes[dest]
                expected.append(f"{x},{y}l{u - x},{v - y}")
        assert sorted(mesh.split("M")[1:]) == sorted(expected)
        assert svg.find(".//g[@class='connectors']/path").get("d").count("M") == 7
        assert len(svg.findall(".//g[@class='connectors']/g/title")) == 6
    assert scene.preview(d, d["frames"], d["summary"]) == Path("showcase/preview.svg").read_text()


def test_replay_rejects_changed_destination_or_wrong_floor_service():
    d = payload()
    row = d["frames"][139]["trained"]
    assert row["actions"][3] == 25
    assert d["nodes"][row["node"][3]] == [0, *d["lifts"][0][5]]
    row["node"][3] = d["frames"][138]["trained"]["node"][3]
    with pytest.raises(AssertionError):
        showcase.validate(d)
    d = payload()
    event = d["frames"][51]["trained"]["take"][0]
    event[1] = (event[1] + 198) % len(d["poi"])
    with pytest.raises(AssertionError):
        showcase.validate(d)
