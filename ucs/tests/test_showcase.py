"""Regression checks for the task-specific policy and offline replay."""

from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.verify import verify


def test_published_episode():
    verify(Path("showcase"))


def test_deadline_features_are_local_and_backward_compatible():
    from ucs import model
    from ucs.env import City

    city = City("bj")
    s = city.reset(jax.random.key(0))._replace(t=j.array(110))
    obs = model.observe(city, s, True)
    np.testing.assert_allclose(obs[1][..., :7], model.observe(city, s)[1])
    assert obs[1].shape[-1] == 10
    far = j.linalg.norm(s.pos[0] - city.points, axis=1) > 500
    hidden = s._replace(last=j.where(far, 2000.0, s.last))
    np.testing.assert_allclose(obs[1][0], model.observe(city, hidden, True)[1][0])
    logits, _, _ = model.policy(model.init(city, 0, True)[0], obs, model.memory())
    assert j.isfinite(logits).all()


def test_independent_clock_diagnostic():
    import json

    from ucs.timeline import inversions

    rows = inversions(json.loads(Path("showcase/trace.json").read_text()))
    np.testing.assert_allclose(
        rows, [[59, 104, 0, 19.349, 2, 7.5], [128, 71, 0, 19.029, 2, 7.5]], atol=0.002
    )


def test_sf_reference_and_metric_views():
    import csv
    import json
    import xml.etree.ElementTree as ET

    from mcs.atlas import CREDIT, covers
    from ucs import sf
    from ucs.data import files

    root = Path("showcase/sf")
    verify(root, city="sf")
    data = json.loads((root / "trace.json").read_text())
    assert covers("sf", data["geo"]["bounds"])
    assert data["geo"]["type"] == "normalized-reference"
    raw = (files("sf") / "poi_location.npy").read_bytes()
    assert raw == Path("datasets/Sanfrancisco/poi_location.npy").read_bytes()
    with Path("release/deadline/sf/episodes.csv").open() as f:
        row = next(
            r
            for r in csv.DictReader(f)
            if (r["group"], r["trial"], r["policy"]) == ("nominal", "0", "trained")
        )
    for metric, value in data["metrics"].items():
        np.testing.assert_allclose(float(row[metric]), value, atol=1e-6)
    for local in [False, True]:
        x, y, width, height = sf.bounds(data, local)
        sx, sy = data["extent"] if local else data["geo"]["metres"]
        np.testing.assert_allclose(width / height, sx / sy)
        project = sf.coords(data, local)
        np.testing.assert_allclose(project((0, 0)), (x, y + height if local else y))
        np.testing.assert_allclose(
            project(data["extent"]), (x + width, y if local else y + height)
        )
    svg = ET.parse(root / "preview.svg")
    labels = list(svg.iter("{http://www.w3.org/2000/svg}text"))
    assert all(float(t.get("font-size")) <= 48 for t in labels)
    assert CREDIT in [t.text for t in labels]
    assert any("非实测 GPS" in t.text for t in labels)
