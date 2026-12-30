"""Public artifacts must follow from the committed task policy."""

import csv
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from mcs import task, verify


def test_published_rollout():
    result = verify.record(task.DEFAULT)
    assert result["branch"] == "jax-e-divert" and result["selected"] > 0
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
    stock = np.asarray([f["stock"] for f in frames])
    charged = np.asarray([f["charged"] for f in frames])
    assert cfg["demand"] == 2 and cfg["memory"] == 1
    assert stock.shape == (501, 5)
    assert np.diff(stock, axis=0).max() <= 0
    assert stock[-1].sum() < stock[0].sum()
    np.testing.assert_allclose(
        stock[0].sum() - stock.sum(-1), charged.sum(-1), atol=1e-4
    )


def test_low_work_does_not_trigger_unnecessary_detour():
    import jax.numpy as j

    s = task.world.reset()
    p = task.world.scene()
    s = s._replace(energy=j.full(2, 12.0), remaining=j.ones_like(s.remaining) * 0.0001)
    # One site per side remains and both vehicles can finish without topping up.
    keep = [np.flatnonzero(mask)[0] for mask in (p[:, 0] < 8, p[:, 0] >= 8)]
    s = s._replace(remaining=j.zeros_like(s.remaining).at[j.array(keep)].set(1.0))
    old, _ = task.policy.observe(s, j.asarray(p), demand=False)
    new, _ = task.policy.observe(s, j.asarray(p), demand=2)
    assert old[:, 7].all() and not new[:, 7].any()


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


def test_skip_return_only_if_the_final_sortie_fits():
    import jax.numpy as j

    state = task.world.reset()
    points = task.world.scene(10002, True)
    keep = [np.flatnonzero(mask)[0] for mask in (points[:, 0] < 8, points[:, 0] >= 8)]
    state = state._replace(
        pos=j.array([[3.0, 8.0], [12.0, 8.0]]),
        energy=j.full(2, 4.0),
        remaining=j.zeros_like(state.remaining).at[j.array(keep)].set(1.0),
    )
    before, _ = task.policy.observe(state, j.asarray(points), demand=1)
    after, _ = task.policy.observe(state, j.asarray(points), demand=2)
    assert before[:, 7].all() and not after[:, 7].any()
    depleted, _ = task.policy.observe(
        state._replace(energy=j.full(2, 1.0)), j.asarray(points), demand=2
    )
    assert depleted[:, 7].all()


def test_blocked_motion_recovery_on_previous_failures():
    from mcs import paired

    cfg_path = task.DEFAULT.parent / "recovery" / "summary.json"
    metrics = json.loads(cfg_path.read_text())
    net, cfg, proof = paired.restore(task.DEFAULT)
    assert metrics["sha256"] == proof
    cases = metrics["diagnostic"]
    maps = np.stack([task.world.scene(c["seed"], True) for c in cases])
    result, _ = task.run(net, cfg, maps, "guarded")
    ratios = np.array([c["after"] for c in cases])
    np.testing.assert_allclose(result["collection"], ratios, atol=1e-5)
    assert ratios.mean() > np.mean([c["before"] for c in cases])
