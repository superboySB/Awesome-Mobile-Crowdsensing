"""Public artifacts must follow from the committed task policy."""

import csv
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from mcs import task, verify


def test_published_rollout():
    result = verify.record(task.DEFAULT)
    assert result["branch"] == "jax-drl-ec3" and result["selected"] > 0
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
    gap = np.linalg.norm(pos[:, 0] - pos[:, 1], axis=1)
    np.testing.assert_allclose(gap, [f["gap"] for f in frames], atol=2e-6)
    assert all(f["connected"] == (f["gap"] <= cfg["link_range"]) for f in frames)
    assert cfg["visibility"] == 1
    np.testing.assert_allclose(
        np.mean([f["connected"] for f in frames[1:]]),
        result["metrics"]["link"],
        atol=1e-6,
    )


def test_clear_segment_can_skip_grid_waypoint():
    from mcs.ec3 import policy, world

    s = world.reset()
    p = np.tile(np.array([[5.3, 9.1, 0.5]], np.float32), (len(world.POI), 1))
    _, old = policy.observe(s, p, 0)
    _, new = policy.observe(s, p, 1)
    delta = p[0, :2] - np.array([8.0, 8.0])
    np.testing.assert_allclose(new[0, 0], delta / np.linalg.norm(delta), atol=1e-6)
    assert not np.allclose(new[0, 0], old[0, 0])


def test_published_paired_means():
    path = task.DEFAULT.parent / "comparison"
    report = json.loads((path / "summary.json").read_text())
    assert report["sha256"] == verify.digest(task.DEFAULT / "best.npz")
    assert report["previous_sha256"] == verify.digest(task.PREVIOUS / "best.npz")
    with (path / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    (sample,) = [
        r
        for r in rows
        if r["method"] == "tuned" and int(r["map_seed"]) == task.MAP_SEED
    ]
    rec = json.loads(Path("showcase/trace.json").read_text())
    assert rec["map_seed"] == task.MAP_SEED
    for key, value in rec["metrics"].items():
        np.testing.assert_allclose(
            value, float(sample[key]), atol=2e-5, rtol=2e-5, err_msg=key
        )
    for method, means in report["means"].items():
        selected = [r for r in rows if r["method"] == method]
        assert [int(r["map_seed"]) for r in selected] == list(range(62000, 62128))
        for metric, value in means.items():
            np.testing.assert_allclose(
                value, np.mean([float(r[metric]) for r in selected])
            )
