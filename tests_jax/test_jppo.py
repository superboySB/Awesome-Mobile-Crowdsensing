import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import pytest

from mcs.jppo.learn import Train, build, rollout, sequences
from mcs.jppo.policy import MEMORY, Prediction, likelihood, make_actor, observe, predict
from mcs.jppo.world import BASE, decode, fairness, metrics, reset, scene, step


def test_upstream_trajectory():
    state, points = reset(), j.asarray(scene())
    rows = json.loads(Path(__file__).with_name("jppo_source.json").read_text())
    for index, row in enumerate(rows):
        a = j.asarray(row["action"])
        state, reward = jax.jit(step)(state, points, a[:, 0] < 0, a[:, 1:].astype(float))
        np.testing.assert_allclose(state.pos, row["pos"], atol=2e-6)
        np.testing.assert_allclose(state.energy, row["energy"], atol=.002)
        np.testing.assert_allclose(state.charged, row["charged"], atol=.002)
        assert state.visits.sum() == row["visits"]
        # At tick 3 the old float16 code lets UAV 2 take a residual after
        # five visits. Our simulator accounts for exactly five shares.
        if index == 2:
            assert 0.18 < reward < 0.19
            assert row["reward"] > .34
        else:
            np.testing.assert_allclose(reward, row["reward"], rtol=.0005, atol=.0001)


def test_charging_requires_mode_and_nonempty_battery():
    s = reset()._replace(pos=j.stack([BASE, BASE]), energy=j.array([14., 0.]))
    mode = decode(j.array(3))
    points = j.asarray(scene()).at[:, :2].set(BASE)
    nxt, _ = step(s, points, mode, j.zeros((2, 2)))
    np.testing.assert_allclose(nxt.energy, [24., 0.])
    assert nxt.visits.sum() == 0
    nxt, _ = step(nxt, points, ~mode, j.zeros((2, 2)))
    assert nxt.visits.sum() > 0
    assert nxt.energy[0] < .001
    assert metrics(nxt, points)["energy"] == pytest.approx(24., abs=.0001)
    assert nxt.charged.sum() == 10


def test_joint_distribution_and_fairness():
    categories = j.arange(4)
    np.testing.assert_array_equal(decode(categories), [[0, 0], [1, 0], [0, 1], [1, 1]])
    y = Prediction(j.zeros((4, 4)), j.zeros((4, 2, 2)), j.ones((4, 2, 2)), j.zeros(4))
    logp, entropy = likelihood(y, categories, y.mean)
    np.testing.assert_allclose(logp, -np.log(4) - 2*np.log(2*np.pi), atol=1e-6)
    np.testing.assert_allclose(entropy, np.log(4) + 2*np.log(2*np.pi*np.e), atol=1e-6)
    assert fairness(j.ones(256)) == 1
    assert fairness(j.ones(20)) == 0


def test_recurrent_windows():
    with pytest.raises(ValueError):
        Train(sequence=3)
    x = j.arange(12).reshape((6, 2))
    np.testing.assert_array_equal(sequences(x, 3), [[0, 1, 6, 7], [2, 3, 8, 9], [4, 5, 10, 11]])


def test_memory_effect_and_gradient():
    model = make_actor(1)
    image, vector = j.ones((1, 8, 8, 6)), j.zeros((1, 2, 16))
    start = j.zeros((1, *MEMORY))
    memory, y0 = predict(model, start, vector, image)
    _, y1 = predict(model, memory, vector, image)
    _, y2 = predict(model, memory, vector, image, False)
    np.testing.assert_allclose(y0.logits, y2.logits, atol=1e-6)
    assert j.linalg.norm(y1.logits - y0.logits) > .001

    def objective(net):
        memory, _ = predict(net, start, vector, image)
        return predict(net, memory, vector, image)[1].logits.sum()

    grad = jax.grad(objective)(model)
    for key in ("read", "write", "query", "input"):
        assert j.linalg.norm(grad[key]) > 0


def test_batched_episode_conservation():
    points = j.stack((scene(), scene(1000, True)))
    row, history = rollout(None, points, jax.random.key(0), method="rule", tape=True)
    assert (row["collection"] > .95).all()
    assert (history.remaining >= 0).all()
    np.testing.assert_allclose(row["energy"], 80 + row["charged"] - history.energy[-1].sum(-1), atol=.001)


def test_ppo_updates_memory_and_both_action_heads():
    cfg = Train(rounds=1, worlds=1, epochs=1, minibatches=1)
    state, update = build(cfg)
    after, losses = update(state, j.asarray(scene())[None], jax.random.key(5))
    assert j.isfinite(losses).all()
    assert j.linalg.norm(after[0]["write"] - state[0]["write"]) > 0
    delta = after[0]["head"][-1][0] - state[0]["head"][-1][0]
    assert j.linalg.norm(delta[:, :4]) > 0
    assert j.linalg.norm(delta[:, 4:8]) > 0


def test_subthreshold_site_is_excluded_without_removing_it():
    points = j.asarray(scene())
    mask = points[:, 2] / 5 <= .0001
    assert mask.sum() == 1
    # The originating environment counts visits, but cannot physically serve this point.
    s = reset()._replace(pos=j.broadcast_to(points[points[:, 2].argmin(), :2], (2, 2)))
    end, _ = step(s, points, j.zeros(2, bool), j.zeros((2, 2)))
    assert (end.remaining[mask] == 5).all()
    assert (end.visits[mask] == 2).all()
    features, _ = observe(end._replace(remaining=mask * 5.), points)
    assert (features[:, 1] == 0).all()



def test_published_results():
    import csv
    from xml.etree import ElementTree

    from mcs.train import digest

    root = Path(__file__).parents[1] / "experiments" / "jppo"
    for variant in ("full", "reset"):
        folder = root / variant
        metadata = json.loads((folder / "run.json").read_text())
        assert digest(folder / "best.npz") == metadata["sha256"]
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
