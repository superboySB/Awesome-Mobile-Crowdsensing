"""GCRL mechanics, graph equivariance, planning and deployment diagnostics."""

import json
from xml.etree import ElementTree as ET

import jax
import jax.numpy as j
import numpy as np
import pytest

from gcrl import data, learn, model, plan, report, view
from gcrl.world import BATTERY, Scenario, World

KEY = jax.random.key(17)


@pytest.mark.parametrize("site", data.SITES.values())
def test_data(site, tmp_path):
    path = data.ROOT / f"{site.folder}.csv"
    if not path.exists():
        pytest.skip("Run ./fetch-traces for the upstream file checks")
    xy = data.traces(site)
    train, val, test = (data.traces(site, name) for name in ("train", "validation", "test"))
    assert xy.shape == (121, site.users, 2)
    np.testing.assert_array_equal(xy, np.concatenate([train, val[1:], test[1:]]))
    (tmp_path / path.name).write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="SHA256"):
        data.traces(site, root=tmp_path)


def test_duplicate_time_user():
    row = b"0,1519894800,2,1\n"
    with pytest.raises(ValueError, match="duplicate"):
        data.parse(b"id,timestamp,x,y\n" + 2 * row, data.SITES["purdue"])


def test_energy_collection_and_exact_radius():
    w = World(Scenario("ncsu"))
    xy = j.array([[2020.0, 1225.0], [120.0, 0.0], [1800.0, 1225.0]])
    s = w.reset(xy, KEY, 0.0)._replace(age=j.array([3.0, 8.0, 2.0]))
    n, r, info = w.step(s, 0, xy)
    np.testing.assert_array_equal(n.age, [1.0, 9.0, 1.0])
    np.testing.assert_allclose(n.energy, [BATTERY - 2527.263] * 2)
    assert float(info["collection"]) == pytest.approx(5 / 3)
    assert float(info["coverage"]) == pytest.approx(2 / 3)
    assert float(r) == pytest.approx(2 / 3 - 6 * 2527.263 / BATTERY)
    assert w.moves.shape == (81, 2, 2)
    np.testing.assert_allclose(w.cost[1], [2527.263, 2384.51357], rtol=1e-6)
    for n in (1, 3):
        assert len(World(Scenario(drones=n)).moves) == 9**n


def test_ranking_matches_all_joint_transitions():
    w = World()
    xy = j.array([[70.0, 50.0], [195.0, 96.0], [110.0, 62.0]])
    s = w.reset(xy, KEY, 0.75)
    nxt_xy = xy + j.array([1.0, -2.0])
    expected = jax.vmap(lambda a: w.step(s, a, nxt_xy)[1])(j.arange(len(w.moves)))
    rank, r = plan.shortlist(w, s, nxt_xy, 0.0)
    np.testing.assert_allclose(rank, expected, atol=1e-6)
    np.testing.assert_allclose(r, expected, atol=1e-6)
    actual = plan.search(w, None, s, 1, 2, 5, 0.0, predict=False, critic=False)
    np.testing.assert_allclose(
        w.step(s, actual, xy)[1], plan.shortlist(w, s, xy, 0.0)[1].max(), atol=1e-6
    )


def test_relation_graph_is_permutation_equivariant():
    w = World()
    p = model.init(KEY)
    xy = j.array([[50.0, 90.0], [140.0, 84.0], [70.0, 21.0]])
    s = w.reset(xy, KEY, 1.0)._replace(age=j.array([2.0, 4.0, 7.0]))
    ix = j.array([1, 2, 0])
    perm = s._replace(people=s.people[ix], age=s.age[ix], velocity=s.velocity[ix], pos=s.pos[::-1])
    np.testing.assert_allclose(model.value(w, p["value"], perm), model.value(w, p["value"], s), atol=1e-6)
    np.testing.assert_allclose(
        model.motion(w, p["motion"], perm), model.motion(w, p["motion"], s)[ix], atol=1e-5
    )


def test_td_terminal_and_graph_gradients():
    w = World()
    p = model.init(KEY)
    xy = j.array([[50.0, 90.0], [140.0, 84.0], [70.0, 21.0]])
    s = w.reset(xy, KEY, 1.0)
    n, r, _ = w.step(s, 4, xy + 2)

    def objective(q):
        return sum(learn.loss(w, q, p["value"], (s, n, r, False)))

    grads = jax.grad(objective)(p)
    for name in ("motion", "value"):
        assert j.all(j.isfinite(grads[name]["affinity"]))
        assert j.linalg.norm(grads[name]["affinity"]) > 0
    terminal = learn.loss(w, p, p["value"], (s, n, r, True))[0]
    assert float(terminal) == pytest.approx(float((model.value(w, p["value"], s) - r) ** 2))


def test_future_blind_paired_report(tmp_path):
    w = World()
    p = model.init(KEY)
    xy = j.tile(j.array([[90.0, 61.0], [43.0, 55.0], [116.0, 86.0]])[None], (4, 1, 1))
    run = jax.jit(lambda x: plan.episode(w, p, x, KEY, 0.0, 0.0, 2, 5, 0.2, tape=True))
    metrics, (prev, actions, nxt, _, info) = run(xy)
    other = run(xy.at[1:].set(0.0))
    assert actions[0] == other[1][1][0]
    np.testing.assert_allclose(metrics["collection"], 1 - (metrics["final_aoi"] - 1) / 3, atol=1e-6)
    test = report.paired({"greedy": {"aoi": [4.0, 6.0]}, "gcrl": {"aoi": [3.0, 5.0]}})
    assert test["gcrl"]["delta_se"] == 0 and test["gcrl"]["delta_greedy"] == -1
    summary = {"test": test, "full": test, "pairs": 2, "cycle": 1}
    tape = jax.device_get((prev, nxt, info))
    path = tmp_path / "curve.csv"
    path.write_text("cycle,aoi\n0,3.0\n1,2.0\n")
    view.render(w, {"gcrl": tape, "greedy": tape}, summary, path, tmp_path)
    ET.parse(tmp_path / "results.svg")
    page = (tmp_path / "replay.html").read_text()
    data = json.loads(page.split("const D=")[1].split(", names=")[0])
    assert len(data["policies"]["gcrl"]["age"]) == 4
