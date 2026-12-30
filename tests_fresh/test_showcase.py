"""Regression checks for the task-specific policy and offline replay."""

import csv
import json
from pathlib import Path

import jax.numpy as j
import numpy as np

from mcs.verify import verify


def test_published_episode():
    verify(Path("showcase"))


def test_last_two_rewards_are_not_bootstrapped():
    from fresh import iqn

    rewards = j.arange(12)[None]
    terminal = j.arange(12)[None] >= 9
    result = iqn.two_step(rewards, terminal, j.full((1, 10, 2, 8), 1e5))
    np.testing.assert_allclose(result[0, -1], 9)
    np.testing.assert_allclose(result[0, -2], 8 + 0.99 * 9)
    assert (result[0, -3] > 1e4).all()


def test_held_out_start_support():
    from fresh import ring, task

    tab = task.build()
    start = ring.sample(tab)
    radius = np.abs(task.STATES[start] - task.STATES[task.CENTER]).max(-1)
    assert np.isin(radius, [3, 4]).all()
    assert len(np.unique(start, axis=0)) == len(start) == 128
    assert np.asarray(tab.valid)[start, 60].all()
    directory = Path("experiments/fresh/outer")
    with (directory / "starts.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    results = json.loads((directory / "summary.json").read_text())
    for method in ["iqn", "previous", "greedy", "random"]:
        selection = [r for r in rows if r["method"] == method]
        np.testing.assert_array_equal(np.array([[r["u1"], r["u2"]] for r in selection], dtype=int), start)
        np.testing.assert_allclose(
            np.mean([float(r["aoi"]) for r in selection]), results["methods"][method]["aoi"], rtol=1e-6
        )
