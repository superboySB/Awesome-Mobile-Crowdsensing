"""Check offline playback data and its GIS representation independently of JAX."""

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from mcs.replay import render


def episode(label="MAPPO"):
    links = np.zeros((3, 2, 2), bool)
    links[2, 0, 1] = True
    return {
        "label": label,
        "city": "sf",
        "bounds": [[-122.5, 37], [-122.4, 37.1]],
        "extent": [100, 200],
        "nodes": [[0, 0], [100, 200]],
        "edges": [[0, 1], [1, 0]],
        "zones": [[10, 20, 30, 40]],
        "stations": [[0, 0]],
        "n_drones": 1,
        "dt": 15,
        "agents": np.array([[[0, 0], [0, 0]], [[50, 100], [0, 0]], [[100, 200], [0, 0]]]),
        "poi": np.array([[[30, 20], [90, 180]]] * 3),
        "aoi": [[1, 0], [2, 1], [3, 1]],
        "emergency": [[0, 0], [0, 1], [0, 0]],
        "visible": [[1, 0], [1, 1], [1, 0]],
        "energy": [[1, 1], [0.9, 1], [0.8, 1]],
        "links": links,
        "relay": links[:, :1, 1:],
        "metrics": {
            "aoi": [1, 2, 2.5],
            "violation": [0, 0, 0],
            "response": [0, 0, 1],
            "energy": [0, 4, 8],
        },
    }


def test_paired_replay(tmp_path):
    label = "</script><script>alert(1)</script>"
    path = tmp_path / "paired" / "run.html"
    render([episode(), episode(label)], path)
    html = path.read_text(encoding="utf-8")
    assert label not in html
    assert "<script src=" not in html
    payload = html.split('id="data">', 1)[1].split("</script>", 1)[0]
    a, b = json.loads(payload)["runs"]
    assert b["label"] == label
    assert a["agents"][0][0][1] > a["agents"][-1][0][1]  # north is up
    assert a["links"] == [[], [], [[0, 1]]]
    assert a["relay"] == [[], [], [[0, 0]]]
    assert a["visible"][-1] == [1, 0]
    assert ET.parse(path.with_suffix(".svg")).getroot().tag.endswith("svg")
    collection = json.loads(path.with_suffix(".geojson").read_text(encoding="utf-8"))
    assert collection["type"] == "FeatureCollection"
    features = {f["properties"]["kind"]: f for f in collection["features"]}
    assert features["uav"]["geometry"]["coordinates"] == [[-122.5, 37], [-122.45, 37.05], [-122.4, 37.1]]
    assert features["uav"]["properties"]["time_s"] == [0, 15, 30]
    assert features["poi"]["geometry"]["type"] == "Point"
    assert features["poi"]["properties"]["time_s"] == [15]
    assert features["service"]["properties"]["time_s"] == 30
    assert features["relay"]["properties"]["car"] == 1


def test_ground_only(tmp_path):
    run = episode()
    run.update(n_drones=0, relay=np.zeros((3, 0, 2), bool), stations=[], zones=[])
    render([run], tmp_path / "ground")
    assert (tmp_path / "ground.html").is_file()


def test_reject_unpaired(tmp_path):
    with pytest.raises(ValueError, match="time step"):
        render([episode(), dict(episode(), dt=30)], tmp_path / "paired.html")
    with pytest.raises(ValueError, match="relay"):
        render([dict(episode(), relay=[])], tmp_path / "invalid.html")


def test_trace_matches_summary():
    import jax

    from mcs.episode import evaluate
    from mcs.replay import from_trace
    from mcs.world import Config, World

    world = World(Config(horizon=4, interval=2, limit=4))
    result, trace = evaluate(world, "hold", trace=True)(None, jax.random.key(7))
    run = from_trace(world, "hold", trace)
    assert not run["visible"][:2, 4:].any()
    assert run["visible"][2, 4:].all()
    assert not run["links"][0].any()
    for field, values in run["metrics"].items():
        np.testing.assert_allclose(values[-1], result[field], rtol=1e-5)
