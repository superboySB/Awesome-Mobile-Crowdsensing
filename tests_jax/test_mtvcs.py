"""Regression checks for CrazyMCS, off-policy learning and task transfer."""

import json
from xml.etree import ElementTree as ET

import jax
import jax.numpy as j
import numpy as np
import pytest

from mtvcs import agent, extract, learn, report, view, world

KEY = jax.random.key(3)


def sample():
    task = jax.tree.map(lambda a: a[0], world.scenarios())
    xy = task.xy.at[0].set(j.array([8.0, 8.0]))
    amount = j.zeros_like(task.amount).at[0].set(1.0)
    task = task._replace(xy=xy, amount=amount, wall=j.zeros_like(task.wall), stations=j.ones((5, 2)))
    return task, world.reset(task)


def test_source_literals_and_task_identity():
    data = extract.load(b"class S:\n def m(self): self.V={'STATION': [[1/2,2/16]]}")
    assert data["STATION"] == [[0.5, 0.125]]
    with pytest.raises(ValueError):
        extract.load(b"class S:\n def m(self): self.V={'x': f()}")
    tasks = world.scenarios()
    np.testing.assert_array_equal(
        (tasks.amount > 0).sum(1),
        [256, 150, 200, 100, 50, 150, 180, 100, 120, 80, 80, 200, 80, 120, 100, 80, 200, 150, 80, 150],
    )
    assert tasks.stations.shape == (20, 5, 2)
    np.testing.assert_array_equal(tasks.moves[:, 12], np.zeros((20, 2)))
    assert [learn.Training(tasks=name).levels for name in ("single", "transfer", "all")] == [1, 14, 20]


def test_concurrent_collection_mass_and_fairness():
    t, s = sample()
    idle = j.array([12, 12])
    new, reward, done = world.transition(t, s, idle)
    assert not done
    assert float(reward) == pytest.approx(20 * 0.2 / (0.2 + 1e-4), rel=1e-5)
    assert float(new.left[0]) == pytest.approx(0.6)
    assert float(new.visits[0]) == 2.0
    assert float(world.metrics(t, new)["fair"]) == pytest.approx(1.0)
    for _ in range(4):
        new, _, _ = world.transition(t, new, idle)
    assert float(new.left.sum()) == 0.0
    assert float(new.used.sum()) == pytest.approx(1.0)


def test_low_energy_limits_demand_and_freezes_terminal():
    task, s = sample()
    s = s._replace(energy=j.array([0.06, 0.08]))
    new, _, done = world.transition(task, s, j.array([12, 12]))
    assert done
    assert float(new.left[0]) == pytest.approx(0.86)
    after, r, _ = world.transition(task, new, j.array([1, 1]))
    assert float(r) == 0.0
    np.testing.assert_array_equal(after.visits, new.visits)
    np.testing.assert_array_equal(after.used, new.used)


def test_station_priority_wall_and_energy_debit():
    task, s = sample()
    task = task._replace(
        stations=task.stations.at[0].set(j.array([8.0, 8.0])), wall=task.wall.at[9, 8].set(True)
    )
    s = s._replace(energy=j.array([10.0, 29.0]))
    new, _, _ = world.transition(task, s, j.array([22, 12]))
    np.testing.assert_array_equal(new.pos, s.pos)
    np.testing.assert_allclose(new.energy, [15.9, 30.0])
    np.testing.assert_allclose(new.filled, [6.0, 1.0])
    np.testing.assert_allclose(new.used, [0.1, 0.0])
    np.testing.assert_array_equal(new.walls, [1.0, 0.0])
    np.testing.assert_array_equal(new.left, s.left)


def test_vtrace_discount_terminal_and_actor_ratio():
    v = j.zeros((3, 1))
    gains = j.array([[1.0], [2.0]])
    target, adv = learn.vtrace(
        gains, j.array([[0.5], [0.0]]), v, j.log(j.array([[0.5, 2.0], [1.0, 1.0]]))
    )
    np.testing.assert_allclose(target, [[1.0, 2.0], [2.0, 2.0]])
    np.testing.assert_allclose(adv, target)
    np.testing.assert_allclose(
        jax.grad(lambda r: learn.vtrace(r, gains, v, j.zeros((2, 1)))[0].sum())(gains), 0.0
    )


def test_popart_preserves_predictions_and_unused_tasks():
    p = agent.init(KEY)
    old = learn.PopArt(j.zeros(20), j.ones(20))
    new, stats = learn.rescale(p, old, j.array([1, 3]), j.array([[14.0, 27.0]]), j.array([[True, False]]))
    x = j.ones((3, agent.HIDDEN))
    np.testing.assert_allclose(
        agent.linear(new["baseline"], x) * stats.std + stats.mean,
        agent.linear(p["baseline"], x),
        atol=1e-6,
    )
    assert stats.mean[1] > 0 and stats.mean[3] == 0


def test_pixel_target_locality_and_dueling_shape():
    frames = j.zeros((3, 1, 16, 16, 6)).at[1, 0, :4, 4:8, :].set(1.0)
    changes = agent.auxiliary(frames)
    assert changes.shape == (2, 1, 16)
    assert (changes[..., 1] == 1).all() and float(changes.sum()) == 2.0
    p = agent.init(KEY)
    q = agent.pixel_q(p, j.zeros((3, 2, agent.HIDDEN)))
    assert q.shape == (3, 2, 2, 16, 25)


def test_training_gradients_and_behavior_lag():
    cfg = learn.Training(batch=2, unroll=4, updates=2)
    state, update = learn.build(cfg, world.scenarios())
    nxt, metrics = update(state, KEY, 0)
    assert all(j.isfinite(v) for v in metrics.values())
    assert float(metrics["pixel"]) > 0
    for name in ("pixel", "action", "policy", "conv"):
        assert j.linalg.norm(nxt[0][name][0] - state[0][name][0]) > 0
        np.testing.assert_array_equal(nxt[1][name][0], state[0][name][0])
    _, metrics2 = update(nxt, jax.random.fold_in(KEY, 1), 1)
    assert metrics2["logratio"] > 0


def test_summary_and_replay(tmp_path):
    results = {
        k: {"efficiency": np.ones((20, 2)) * v}
        for k, v in {"legal": 0.1, "frontier": 0.15, "transfer": 0.2}.items()
    }
    pooled = report.summarize(results)
    assert pooled["heldout"]["transfer"]["delta_legal"] == pytest.approx(0.1)
    t, s = sample()
    tape = jax.tree.map(lambda v: np.stack((v, v)), s)
    path = tmp_path / "log"
    path.write_text("step,efficiency\n0,0.1\n2,0.2\n")
    view.render(
        tmp_path, jax.device_get(t), {"frontier": tape, "transfer": tape}, dict(pairs=2, **pooled), path
    )
    ET.parse(tmp_path / "results.svg")
    text = (tmp_path / "replay.html").read_text()
    assert json.loads(text.split("const data=")[1].split(", $=")[0])["radius"] == 1.0


def test_deployment_respects_legal_actions_and_waits_after_completion():
    from mtvcs import rollout

    task, state = sample()
    state = state._replace(energy=j.array([4.0, 1.0]), left=state.left * 0)
    options, valid = world.options(task, state, world.geometry(task, state))
    scores = rollout.reserve_scores(j.zeros_like(options[..., 0]), options, valid)
    assert j.all(j.where(valid, True, scores < -1e6))
    np.testing.assert_array_equal(scores.argmax(-1), [0, 0])
    task, state = jax.tree.map(lambda x: x[None], (task, state))
    scores = rollout.conserve(
        j.zeros_like(options[None, ..., 0]), options[None], valid[None], task, state
    )
    np.testing.assert_array_equal(scores.argmax(-1), [[12, 12]])
