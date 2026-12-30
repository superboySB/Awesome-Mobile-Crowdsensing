"""Public artifacts must follow from the committed task policy."""

import csv
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from mcs import task, verify


def test_published_rollout():
    result = verify.record(task.DEFAULT)
    assert result["branch"] == "jax-jppo-convntm" and result["selected"] > 0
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
    assert cfg["reserve"] == 2
    weights = np.asarray([f["attention"] for f in frames[1:]])
    assert weights.shape == (500, 4) and np.ptp(weights) > 0.01
    np.testing.assert_allclose(weights.sum(1), 1.0, atol=5e-7)
    for f in frames[1:]:
        np.testing.assert_array_equal(
            task.world.decode(np.array(f["command"])), f["mode"]
        )


def test_route_reserve_changes_behavior():
    import jax.numpy as j

    state = task.world.reset()._replace(energy=j.full(2, 14.0))
    points = j.asarray(task.world.scene())
    fixed, _ = task.policy.observe(state, points, reserve=False)
    adaptive, _ = task.policy.observe(state, points, reserve=2)
    assert fixed[:, 5].all() and not adaptive[:, 5].any()


def test_published_paired_means():
    path = task.DEFAULT.parent / "comparison"
    report = json.loads((path / "summary.json").read_text())
    assert report["sha256"] == verify.digest(task.DEFAULT / "best.npz")
    assert report["previous_sha256"] == verify.digest(task.PREVIOUS / "best.npz")
    assert report["pilot_sha256"] == verify.digest(
        task.DEFAULT.parent / "pilot" / "best.npz"
    )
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
        assert [int(r["map_seed"]) for r in selected] == list(range(64000, 64128))
        for metric, value in means.items():
            np.testing.assert_allclose(
                value, np.mean([float(r[metric]) for r in selected])
            )


def test_approach_checks_the_first_endpoint():
    import jax.numpy as j

    state = task.world.reset()
    points = j.asarray(task.world.scene(20001, True))
    # 17 samples over the entire segment miss the corner of cell (10,13).
    start = j.array([10.661137, 12.227404])
    direction = j.array([-0.6262015, 0.77966124])
    target = start + 2.609391 * direction
    assert not task.world.legal(start + direction)
    state = state._replace(pos=state.pos.at[1].set(start))
    points = points.at[:, :2].set(target)
    _, axes = task.policy.observe(state, points, reserve=2)
    assert task.world.legal(start + axes[1, 0])
