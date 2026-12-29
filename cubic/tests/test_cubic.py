import jax
import jax.numpy as j
import numpy as np
import pytest

from cubic.env import A, E, T, World, crossing
from cubic.model import compress, correlate, init, memory, policy
from cubic.report import simulate


@pytest.mark.parametrize(
    "name,n,people,blocks,solo", [("KAIST", 131, 92, 85, 0.3387581), ("NCSU", 104, 35, 99, 0.02453216)]
)
def test_source_and_conservation(name, n, people, blocks, solo):
    w = World(name)
    assert w.values.shape == (n,)
    assert w.people.shape == (T, people, 2)
    assert len(w.polygons) == blocks
    assert w.sites.shape == (6, 2)
    assert np.all(np.asarray(w.arrivals) >= 0.0)
    s = w.reset(jax.random.key(1))
    image, loc = w.observe(s)
    assert image.shape == (6, 20, 20, 5)
    np.testing.assert_allclose(image[:, 10, 10, 3], E)
    np.testing.assert_allclose(w.summary(s)["solo"], solo, atol=1e-6)
    rng = np.random.default_rng(9)
    actions = j.array(rng.normal(size=(T, A, 2)), j.float32)

    def one(s, a):
        nxt, r, take = w.step(s, a)
        return nxt, (r, take)

    end, (reward, take) = jax.jit(lambda s, a: jax.lax.scan(one, s, a))(s, actions)
    assert np.all(np.isfinite(reward))
    np.testing.assert_allclose(end.initial, end.remaining + end.human + take.sum((0, 1)), atol=2e-5)
    np.testing.assert_allclose(end.energy + end.move_cost + end.collect_cost, E + end.charged, atol=2e-5)
    assert np.all((take > 0).sum(1) <= 1)
    assert end.complete
    assert np.all((end.energy >= 0) & (end.energy <= E))
    assert np.all((loc >= 0) & (loc <= 13))


def test_contention_recharge_collision_and_reward():
    w = World("KAIST")
    s = w.reset(jax.random.key(3))
    same = j.zeros((A, 2))
    old = s.xy[0]
    w.arrivals = w.arrivals.at[0].set(0.25)
    moved, reward, take = w.step(s, same)
    in_range = np.linalg.norm(w.poi - old, axis=1) < 60
    assert in_range.sum() == 2
    np.testing.assert_array_equal(take[0], 5 * in_range)
    assert take[1:].sum() == 0
    np.testing.assert_array_equal(moved.human, 0.25 * (~in_range))
    counts = np.array(w.humans[0]) + in_range
    fairness = counts.sum() ** 2 / (len(counts) * (counts**2).sum())
    np.testing.assert_allclose(reward[0], min(10, 3 * fairness * 10 / (1 + 1e-5)), atol=1e-5)
    parked = s._replace(xy=w.sites, energy=j.full(A, 8.0))
    refuel, bonus, _ = w.step(parked, same)
    np.testing.assert_allclose(refuel.charged, 12.0)
    assert (bonus >= 6.0).all()
    assert crossing(
        j.array([[1.0, 0.0], [0.0, 5.0]]),
        j.array([[3.0, 0.0], [3.0, 5.0]]),
        j.array([[2.0, -1.0]]),
        j.array([[2.0, 1.0]]),
    ).tolist() == [True, False]


def test_gated_patch_and_gradient():
    w = World("NCSU")
    image, loc = w.observe(w.reset(jax.random.key(0)))
    obs = compress(image[None]), loc[None]
    p = init(42)
    h, (_, v) = policy(p, memory(1), obs)
    mask = np.zeros((16, 16), bool)
    x, y = loc[0].tolist()
    mask[x : x + 3, y : y + 3] = True
    assert np.all(h[0, :, ~mask] == 0)
    assert np.linalg.norm(h) > 0.0

    def criterion(params):
        def step(h, _):
            h, (_, v) = policy(params, h, obs)
            return h, v

        return jax.lax.scan(step, memory(1), None, length=5)[1].sum()

    grad = jax.jit(jax.grad(criterion))(p)
    for layer in ("write", "gates", "query", "read", "context"):
        assert np.linalg.norm(grad[layer][0]) > 1.0e-9
    q = j.ones((1, A, 3, 3, 4))
    scores = correlate(q, j.ones_like(h))
    np.testing.assert_allclose(scores[:, :, 0, 0], 16)
    np.testing.assert_allclose(scores[:, :, 5, 5], 36)
    assert v.shape == (1, 6)


def test_rollouts_are_paired():
    w = World("KAIST")
    keys = jax.random.split(jax.random.key(10), 2)
    run = simulate(w, "random", 0.55)
    first, _ = run(init(1), keys, 1.0)
    second, _ = run(init(2), keys, 1.0)
    np.testing.assert_array_equal(first["dcr"], second["dcr"])


def test_preflight_keeps_invalid_proposals_separate():
    from cubic.report import preflight

    w = World("NCSU")
    s = w.reset(jax.random.key(0))._replace(xy=j.ones((A, 2)))
    cmd = -j.ones((A, 2))
    proposed, _, _ = w.step(s, cmd)
    np.testing.assert_allclose(proposed.hits, 1.0)
    adjusted, rejected = preflight(w, s, cmd)
    assert rejected.all()
    np.testing.assert_allclose(adjusted, 0.0)
    actual, _, _ = w.step(s, adjusted)
    np.testing.assert_allclose(actual.hits, 0.0)


def test_guarded_training_counts_rejections_before_ppo():
    from cubic.train import rollout

    w = World("KAIST")
    key = jax.random.key(789)
    (last, count), _ = jax.jit(lambda p: rollout(w, p, key, 2, 1.0, 0.55, 0.75))(init(99))
    assert (count > 0).all()
    assert (last.hits == 0).all()


def test_nearby_wall_turns_without_seeing_a_distant_map():
    from cubic.report import limit_local

    w = World("NCSU")
    s = w.reset(jax.random.key(55))
    cmd = j.tile(j.array([0.5, 0.0]), (A, 1))
    clear = j.zeros((A, 20, 20))
    kept, changed, stopped, turned = limit_local(w, s, cmd, clear)
    np.testing.assert_allclose(kept, cmd)
    assert not (changed | stopped | turned).any()
    wall = clear.at[:, 13, :].set(-1.0)
    adjusted, changed, stopped, turned = limit_local(w, s, cmd, wall)
    assert changed.all() and turned.all() and not stopped.any()
    assert (j.abs(adjusted[:, 1]) > 1.0e-4).all()
    assert (j.linalg.norm(adjusted, axis=-1) <= 0.5 + 1.0e-6).all()
    stationary = limit_local(w, s, j.zeros_like(cmd), wall)[0]
    np.testing.assert_allclose(stationary, 0.0)


def test_pair_indices_are_checked(tmp_path):
    import json

    from cubic.compare import compare

    for name in ("base", "guarded"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "results.json").write_text(
            json.dumps({"city": "NCSU", "episodes": 2, "seed": 7, "flight_scale": 0.55, "sha256": name})
        )
        lines = ["group,policy,trial,dcr,fairness,hit,rejected,changed,turned,stopped"]
        lines.extend(
            f"{group},trained,{t},0.5,0.5,0,{5 if name == 'base' else 3},0,0,0"
            for group in ("nominal", "preflight", "local")
            for t in range(2)
        )
        (directory / "episodes.csv").write_text("\n".join(lines))
    result = compare(tmp_path / "base", tmp_path / "guarded")
    assert result["training_checked"]["rejected"]["change"] == -2.0
    assert result["training_checked"]["rejected"]["paired_se"] == 0.0
    (tmp_path / "guarded" / "episodes.csv").write_text("\n".join(lines[:-1]))
    with pytest.raises(ValueError, match="Missing"):
        compare(tmp_path / "base", tmp_path / "guarded")
