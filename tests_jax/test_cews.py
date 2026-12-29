import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import pytest

from mcs.cews.learn import Train, build, likelihood, rollout
from mcs.cews.policy import curiosity, make_emd
from mcs.cews.world import BASE, GRID, encode, legal, reset, scene, step


def test_adapted_upstream_trajectory():
    state, points = reset(), j.asarray(scene())
    rows = json.loads(Path(__file__).with_name("cews_source.json").read_text())
    for row in rows:
        state, reward = jax.jit(step)(state, points, j.array(row["category"]), j.asarray(row["heading"]))
        np.testing.assert_allclose(state.pos, row["pos"], atol=2e-6)
        np.testing.assert_allclose(state.energy, row["energy"], atol=.001)
        np.testing.assert_allclose(state.stock, row["stock"], atol=.001)
        np.testing.assert_allclose(reward, row["reward"], atol=1e-6)
        assert state.visits.sum() == row["visits"]
    assert state.collisions.sum() == 1


def test_sparse_milestones_and_repeated_threshold():
    points = j.asarray(scene()).at[:, :2].set(8.).at[:, 2].set(.1)
    state = reset()
    rewards = []
    for t in range(4):
        state, r = step(state, points, j.array(0), j.array([t % 2, t % 2]))
        rewards.append(float(r))
    # Reaching or exceeding 60% raises the milestone bonus. Never credit
    # several successive thresholds on a single joint decision.
    assert rewards == [1., 5., 5., 5.]
    assert state.milestone == 5
    assert (state.remaining == 0).all() and (state.visits == 5).all()
    assert float(state.collected.sum()) == pytest.approx(10., abs=1e-5)


def test_station_priority_and_charge_reward():
    state = reset(stock=13.)._replace(pos=j.stack([BASE[0], BASE[0]]), energy=j.array([21., 21.]))
    new, reward = step(state, j.asarray(scene()), j.array(3), j.array([0, 1]))
    np.testing.assert_allclose(new.charged, [10., 3.])
    # Only the first worker refilled > 20% of capacity.
    assert reward == 1 and new.stock[0] == 0 and new.stock[1] == 13
    assert new.visits.sum() == 0
    dead = new._replace(energy=j.zeros(2))
    after, _ = step(dead, j.asarray(scene()), j.array(3), j.array([1, 0]))
    assert after.energy.sum() == 0


def test_embedding_indices_and_geometry():
    np.testing.assert_array_equal(encode(j.asarray(GRID)), np.arange(441))
    np.testing.assert_array_equal(legal(j.array([[0., 0.], [16., 16.], [4., 7.], [4.5, 7.]])),
                                  [True, True, True, False])
    y, _ = likelihood(j.zeros((1, 4)), j.zeros((1, 2, 8)), j.zeros(1, int), j.zeros((1, 2), int))
    np.testing.assert_allclose(y, -np.log(4)-np.log(8), atol=1e-6)


def test_embedding_forward_loss_uses_navigation_and_both_embeddings():
    emd = make_emd(1)
    start, end = j.array([[1, 2]]), j.array([[3, 4]])
    action = j.array([[5, 6]])
    value, gradient = jax.value_and_grad(lambda p: curiosity(p, start, end, action).sum())(emd)
    assert value > 0
    assert value != curiosity(emd, start, end, action + 1).sum()
    nonzero = j.linalg.norm(gradient["embedding"], axis=-1) > 0
    np.testing.assert_array_equal(j.where(nonzero)[0], [1, 2, 3, 4])
    zero = jax.tree.map(j.zeros_like, emd)
    assert curiosity(zero, start, end, action).sum() == 0


def test_optimizer_and_actual_bonus():
    with pytest.raises(ValueError):
        Train(stock=-1)
    cfg = Train(worlds=1, rounds=1, minibatches=1, epochs=1)
    state, update = build(cfg)
    new, row = update(state, j.asarray(scene())[None], jax.random.key(3))
    assert j.isfinite(row).all()
    assert row[5] > 0
    assert j.linalg.norm(state[0]["filter"] - new[0]["filter"]) > 0
    assert j.linalg.norm(state[2]["embedding"] - new[2]["embedding"]) > 0


@pytest.mark.parametrize("agents,sites", [(1, 256), (2, 100)])
def test_complete_episode(agents, sites):
    points = j.asarray(scene(sites=sites))[None]
    row, history = rollout(None, points, jax.random.key(0), method="rule", tape=True, agents=agents)
    assert history.pos.shape == (500, 1, agents, 2)
    assert (history.remaining >= 0).all() and (history.stock >= 0).all()
    np.testing.assert_allclose(row["energy"], 40*agents + row["charged"] - history.energy[-1].sum(-1), atol=.002)
    np.testing.assert_allclose(row["charged"], 80 - history.stock[-1].sum(-1), atol=.0005)
    if agents == 2:
        assert row["collection"][0] > .99



def test_published_results():
    import csv
    from xml.etree import ElementTree

    from mcs.train import digest

    root = Path(__file__).parents[1] / "experiments" / "cews"
    for variant in ("emd", "plain"):
        folder = root / variant
        metadata = json.loads((folder / "run.json").read_text())
        assert digest(folder / "best.npz") == metadata["sha256"]
        assert digest(folder / "emd.npz") == metadata["emd_sha256"]
        with (folder / "validation.csv").open() as stream:
            curve = list(csv.DictReader(stream))
        assert int(curve[-1]["transitions"]) == 10_000_000
        with np.load(folder / "best.npz", allow_pickle=False) as model:
            best = max(curve, key=lambda row: float(row["score"]))
            assert int(model["step"]) == int(best["round"])
    out = root / "eval"
    for file in ("overview.svg", "training.svg"):
        ElementTree.parse(out / file)
    payload = (out / "replay.html").read_text().split("const data=")[1].split(";\n")[0]
    replay = json.loads(payload)
    with (out / "episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads((out / "summary.json").read_text())
    for method, trace in replay["traces"].items():
        assert len(trace["pos"]) == len(trace["energy"]) == len(trace["mode"]) == 501
        first = next(row for row in rows if row["method"] == method)
        for field, series in trace["series"].items():
            assert float(first[field]) == pytest.approx(series[-1], abs=.002)
        paired = [row for row in rows if row["method"] == method and row["scenario"] == "resampled"]
        assert [int(row["id"]) for row in paired] == list(range(30000, 30064))
        expected = np.mean([float(row["efficiency"]) for row in paired])
        assert summary["resampled"][method]["efficiency"] == pytest.approx(expected)
