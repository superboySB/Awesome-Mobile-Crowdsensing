"""Public artifacts must follow from the committed task policy."""

import csv
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from mcs import task, verify


def test_published_rollout():
    result = verify.record(task.DEFAULT)
    assert result["branch"] == "jax-drl-cews" and result["selected"] > 0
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
    assert cfg["stabilized"]
    assert 0 < max(f["novelty"] for f in frames) <= 0.2
    assert all(0 <= h < 8 for f in frames[1:] for h in f["heading"])
    assert np.diff([f["stock"] for f in frames], axis=0).max() <= 0
    init = task.policy.make_emd(cfg["seed"])
    actual = task.load(task.DEFAULT / "emd.npz", init)
    # The GPU and CPU normal transforms differ by a few float32 ULPs.
    np.testing.assert_allclose(init["embedding"], actual["embedding"], atol=3e-7)


def test_visit_weight_independent_per_worker_and_episode():
    import jax.numpy as j

    cells = j.array([[[8, 8], [3, 4]], [[8, 8], [5, 6]], [[8, 8], [5, 4]]])
    expected = [[1.0, 1.0], [2**-0.5, 1.0], [3**-0.5, 2**-0.5]]
    np.testing.assert_allclose(task.learn.episodic_novelty(cells), expected)
    np.testing.assert_allclose(task.learn.episodic_novelty(cells[-1:]), 1.0)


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
