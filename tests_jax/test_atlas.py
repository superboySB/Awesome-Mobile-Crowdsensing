"""Geographic checks independent of Chromium, GPU hardware and network access."""

import base64
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from mcs import atlas, tracks
from mcs.data import load_scene
from mcs.replay import render

DATA = Path(__file__).resolve().parents[1] / "datasets"


@pytest.mark.parametrize("city", sorted(atlas.MAPS))
def test_raster_is_registered_and_checked(city):
    meta = atlas.MAPS[city]
    (w, s), (e, n) = meta["bounds"]
    rect = atlas.image_rect(city, meta["bounds"], 0, 0, 700, 500)
    np.testing.assert_allclose(rect, [0, 0, 700, 500])
    # A crop of the north-west quarter keeps the image origin.
    bounds = [[w, (s + n) / 2], [(w + e) / 2, n]]
    rect = atlas.image_rect(city, bounds, 4, 5, 400, 200)
    np.testing.assert_allclose(rect, [4, 5, 800, 400])
    snippet = ET.fromstring(atlas.svg_image(city, bounds, 4, 5, 400, 200))
    data = base64.b64decode(snippet[0].attrib["href"].split(",")[1], validate=True)
    assert data[8:12] == b"WEBP"
    assert snippet.attrib["overflow"] == "hidden"
    with pytest.raises(ValueError):
        atlas.image_rect(city, [[0, 0], [1, 1]], 0, 0, 1, 1)


@pytest.mark.parametrize(("city", "folder", "count"), [("kaist", "KAIST", 92), ("sf", "Sanfrancisco", 536)])
def test_original_tracks_and_geojson(city, folder, count):
    batch = tracks.read_tracks(DATA / folder / "ground_trajs.csv")
    assert batch.xy.shape == (121, count, 2)
    assert len(batch.ids) == count
    assert batch.timestamps[-1] - batch.timestamps[0] == 1800
    np.testing.assert_allclose(batch.speed_mps() * 15, batch.distance_m())
    scene = load_scene(city)
    np.testing.assert_array_equal(batch.xy.astype(np.float32), scene.xy)
    assert atlas.covers(city, scene.bounds)
    xy = np.stack([np.zeros(2), scene.extent])
    np.testing.assert_allclose(tracks.wgs84(xy, scene.bounds, scene.extent), scene.bounds)
    assert tracks.visible_intervals([True, False, True, True]).tolist() == [[0, 1], [2, 4]]


def test_city_replay_does_not_fetch_tiles(tmp_path):
    import jax

    from mcs.episode import evaluate
    from mcs.replay import from_trace
    from mcs.world import Config, World

    world = World(Config(road=True, road_map=2, limit=2, horizon=2, interval=0))
    _, tape = evaluate(world, "hold", trace=True)(None, jax.random.key(1))
    run = from_trace(world, "hold", tape)
    out = tmp_path / "sample.html"
    render([run], out)
    html = out.read_text()
    assert html.count("data:image/webp;base64,") == 1 and "tiles.openfreemap.org" not in html
    assert atlas.CREDIT in out.with_suffix(".svg").read_text()
    features = json.loads(out.with_suffix(".geojson").read_text())["features"]
    car = next(f["properties"] for f in features if f["properties"]["kind"] == "car")
    assert car["segment_speed_mps"] == [0, 0] and car["distance_m"] == 0
    start, stats, (states, actions, links, relay) = tape
    wrong = states._replace(node=states.node.at[0, 0].add(1))
    with pytest.raises(ValueError, match="directed road graph"):
        from_trace(world, "invalid", (start, stats, (wrong, actions, links, relay)))
