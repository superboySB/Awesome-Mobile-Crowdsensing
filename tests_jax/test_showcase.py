"""Public artifacts must follow from the committed task policy."""

import csv
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from mcs import task, verify


def test_published_rollout():
    result = verify.record(task.DEFAULT)
    assert result["branch"] == "jax-drl-mtvcs" and result["selected"] > 0
    cfg = json.loads((task.DEFAULT / "config.json").read_text())
    for name, content in verify.render(result).items():
        path = Path("showcase") / name
        assert path.read_text() == content, name
    ElementTree.parse("showcase/preview.svg")
    frames = result["frames"]
    assert [f["t"] for f in frames] == list(range(task.STEPS + 1))
    pos = np.array([f["pos"] for f in frames])
    assert pos.shape == (task.STEPS + 1, 2, 2) and np.ptp(pos, axis=0).min() > 1.0
    left = np.ones(len(result["sites"]))
    weights = np.asarray(result["sites"])[:, 2]
    for f in frames:
        for i, x in f["updated"]:
            assert 0 <= x <= left[i]
            left[i] = x
        np.testing.assert_allclose(
            1.0 - weights @ left / weights.sum(), f["metrics"]["collection"], atol=1e-5
        )
    assert cfg["training"]["routed"] == 2
    actions = np.asarray([f["command"] for f in frames[1:]])
    assert ((actions >= 0) & (actions < 25)).all()
    assert all(f["step"] == f["t"] for f in frames)
    assert result["metrics"]["walls"] == 0
    rows = list(
        csv.DictReader((task.DEFAULT.parent / "comparison" / "episodes.csv").open())
    )
    (event,) = [
        r for r in rows if (r["policy"], r["task"], r["trial"]) == ("cost", "17", "0")
    ]
    for k, v in result["metrics"].items():
        np.testing.assert_allclose(v, float(event[k]), atol=1e-5, rtol=1e-5)


def test_serviceable_cells_exclude_depots_and_walls():
    from mtvcs import routing

    wall = np.zeros((16, 16), bool)
    wall[3, 4] = True
    xy = np.array([[4.0, 4.0], [5.0, 5.0]])
    pads = np.array([[4.0, 4.0]])
    moves = (np.indices((5, 5)).reshape(2, -1).T - 2) * 0.5
    route = routing.table(xy, np.ones(2), pads, wall, 1.0, moves)
    assert np.all(route[:, 0] == routing.UNREACHABLE)
    assert np.all(route[6 * 32 + 8] == routing.UNREACHABLE)
    assert route[8 * 32 + 8, -1] == route[10 * 32 + 10, 1] == 0
    assert 0 < route[8 * 32 + 8, 1] < routing.UNREACHABLE
