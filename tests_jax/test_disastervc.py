"""Substitute-scene constraints and regression checks for the DisasterVC algorithms."""

import json
from xml.etree import ElementTree as ET

import jax
import jax.numpy as j
import numpy as np
import pytest

from disastervc import learn, network, report, rollout, scene, view

KEY = jax.random.key(25)


@pytest.fixture(scope="module")
def game():
    return scene.Scene()


def test_geometry_workload_and_altitude(game):
    s = game.reset(KEY)
    assert game.points.shape == (96, 2)
    assert np.all((s.offered >= 130) & (s.offered <= 260))
    opt = game.options(s)
    assert opt.valid[:, 0].all() and not opt.valid[:, 6].any()
    np.testing.assert_array_equal(opt.pos[:, 0], s.pos)
    assert game.cost[5] > game.cost[6]
    assert (opt.time[:, 6] == 0).all()
    for n in [1, 5]:
        env = scene.Scene(scene.Config(drones=n, points=35))
        assert env.reset(KEY).pos.shape == (n, 3)
        assert env.image(env.reset(KEY)).shape == (12, 12, 4, 3)


def test_obstacle_and_energy_threshold(game):
    s = game.reset(KEY)
    x, y = np.argwhere(np.asarray(game.wall) > 0)[0]
    s = s._replace(pos=s.pos.at[0].set(j.array([x, y, 3])))
    z = int(game.wall[x, y])
    s = s._replace(pos=s.pos.at[0, 2].set(z))
    next_state, _, _ = game.step(s, j.array([6, 0, 0]))
    np.testing.assert_array_equal(s.pos[0], next_state.pos[0])
    assert next_state.collisions == 1
    assert next_state.battery[0] < s.battery[0]
    # Low horizontal flight power must never permit cost-free moves after deactivation.
    threshold = (game.cost.min() + game.cost[0]) / 2
    s = game.reset(KEY)._replace(battery=j.array([threshold, 100.0, 100.0]))
    opt = game.options(s)
    np.testing.assert_array_equal(opt.valid[0], [True] + [False] * 6)
    n, _, _ = game.step(s, j.array([1, 0, 0]), opt)
    np.testing.assert_array_equal(n.pos[0], s.pos[0])
    assert n.battery[0] == s.battery[0]


def test_propagation_occlusion():
    wall = np.zeros((12, 12), int)
    src = np.array([[30.0, 40.0]])
    delta = np.array([160.0, 160.0, 45.0])
    dist, clear = scene.propagation(wall, delta, src)
    wall[0, 0] = 1
    other, blocked = scene.propagation(wall, delta, src)
    np.testing.assert_allclose(dist, other)
    assert clear[0, 0] > blocked[0, 0] + 15


def test_one_receiver_capacity_drops_and_no_double_count(game):
    s = game.reset(KEY)
    opt = game.options(s)
    dist = j.full_like(opt.distance, 999.0).at[..., 0].set(20.0)
    opt = opt._replace(distance=dist, snr=j.full_like(opt.snr, 10.0))
    action = j.zeros(3, j.int32)
    n, r, _ = game.step(s, action, opt)
    capacity = 2.5 * 15 * np.log2(11)
    assert float((s.remaining - n.remaining).sum()) == pytest.approx(capacity, rel=1e-5)
    assert float(n.dropped) == 0.0 and r > 0
    np.testing.assert_allclose(n.battery[1:], s.battery[1:] - game.cost[0])
    failed, _, _ = game.step(s, action, opt._replace(snr=j.zeros_like(opt.snr)))
    np.testing.assert_array_equal(failed.remaining, s.remaining)
    assert float(failed.dropped) == pytest.approx(37.5)


def test_masked_relational_attention_and_voxel_rewards():
    p = network.init(KEY, 3)
    x = jax.random.normal(KEY, (1, network.CELLS, network.WIDTH))
    a = network.attention(p, x, 4)
    changed = network.attention(p, x.at[:, -1].set(10.0), 4)
    np.testing.assert_allclose(a[:, :-1], changed[:, :-1])
    assert not np.isclose(a[:, -1], changed[:, -1]).all()
    images = j.zeros((2, 1, 12, 12, 4, 3)).at[1, 0, :4, :4, :2, :].set(1.0)
    change = network.changes(images)
    assert change.shape == (1, 1, 18)
    assert change[0, 0, 0] == 1 and change.sum() == 1


def test_vtrace_mean_importance_and_target_ratio():
    reward = j.array([[1.0], [2.0]])
    disc = j.array([[0.5], [0.0]])
    log_ratio = j.log(j.array([[[0.5, 2.0]], [[1.0, 1.0]]]))
    target, adv = learn.vtrace(log_ratio, reward, disc, j.zeros((3, 1)))
    np.testing.assert_allclose(target[:, 0], [0.75 * (1 + 0.995), 2.0])
    np.testing.assert_allclose(adv[:, 0], [[1.0, 2.0], [2.0, 2.0]])
    worker = j.log(j.array([0.6, 0.6, 0.6, 0.6]))
    frozen = j.log(j.array([0.1, 0.1, 0.6, 0.6]))
    live = j.log(j.array([0.6, 0.6, 0.12, 0.12]))
    result = learn.conservative(live, worker, frozen, j.array([1.0, -1.0, 1.0, -1.0]))
    np.testing.assert_allclose(result, [1.4, -2.0, 0.2, -0.6], rtol=1e-6)


def test_repetitive_buffer_update_count_and_frozen_actions(game):
    cfg = learn.Training(blocks=2, batch=2)
    state, block = learn.build(game, cfg)
    new, stats = block(state, KEY)
    assert all(np.isfinite(v) for v in stats.values())
    assert stats["drift"] > 0 and stats["pixel"] > 0
    counts = [int(v) for v in jax.tree.leaves(new[1]) if v.ndim == 0 and v.dtype == j.int32]
    assert counts and all(n == cfg.slots * cfg.visits for n in counts)
    for name in ("conv", "qkv", "score", "pc", "actor"):
        assert j.linalg.norm(new[0][name][0] - state[0][name][0]) > 0
    with pytest.raises(ValueError):
        learn.Training(slots=3)


def test_recorded_trial_and_replay(game, tmp_path):
    run = rollout.evaluator(game, 0, "frontier", trace=True)
    scores, tape = jax.device_get(run(None, jax.random.split(KEY, 1)))
    first, steps, actions = tape
    trajectory = jax.tree.map(lambda x, y: np.concatenate([x, y[:, 0]]), first, steps)
    assert trajectory.pos.shape == (81, 3, 3)
    assert np.all(np.diff(trajectory.battery, axis=0) <= 1e-5)
    assert np.min(trajectory.battery) > -1e-4
    assert np.all(np.diff(trajectory.remaining, axis=0) <= 1e-5)
    assert float(scores["collisions"][0]) == 0
    summary = report.summarize({"frontier": {k: np.repeat(v, 2) for k, v in scores.items()}})
    assert summary["frontier"]["se_frontier"] == 0.0
    path = tmp_path / "validation.csv"
    path.write_text("block,efficiency\n0,0.5\n2,1.1\n")
    view.render(
        tmp_path,
        game,
        {"frontier": (trajectory, actions[:, 0])},
        {"test": summary, "shifted": summary, "pairs": 2},
        path,
    )
    ET.parse(tmp_path / "results.svg")
    page = (tmp_path / "replay.html").read_text()
    data = json.loads(page.split("const data=")[1].split(", $=")[0])
    assert len(data["runs"]["frontier"]["pos"]) == 81 and data["roads"]


def test_domain_randomization_consistent_geometry_and_shadow(game):
    bank = learn.layout_bank(game, 2)
    other = learn.select_layout(game, bank, 1)
    expected = scene.Scene(scene.Config(terrain_seed=22))
    for k in ["wall", "occupied", "snr"]:
        np.testing.assert_array_equal(getattr(other, k), getattr(expected, k))
    assert np.any(np.asarray(game.snr) != np.asarray(other.snr))


def test_temporal_preview_matches_recorded_policy():
    from pathlib import Path

    from mcs.verify import verify

    verify(Path("showcase"))
    row = json.loads(Path("showcase/trace.json").read_text())
    assert row["selected"] == 2940 and len(row["frames"]) == 81
