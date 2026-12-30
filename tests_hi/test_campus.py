import jax
import jax.numpy as j
import numpy as np
import pytest

from hi import maps, ppo
from hi import world as w


@pytest.mark.parametrize("city,nodes,people", [("NCSU", 148, 33), ("purdue", 60, 59)])
def test_real_graph_and_demand(city, nodes, people):
    m = maps.read(city)
    assert m.points.shape == (1, 100, 2)
    assert m.dest.shape == (nodes, 20)
    assert m.length[m.center, 0] == 0
    assert (np.diff(np.minimum(1e6, np.array(m.length)), axis=1) >= 0).all()
    walk = maps.read(city, moving=True, actions=10)
    assert walk.points.shape == (101, people, 2)
    assert (walk.points[100] != walk.points[0]).any()
    np.testing.assert_allclose(walk.length, m.length[:, :10])
    s = w.reset(m, jax.random.key(0), False)
    s1, _, _, _ = w.step(m, s, 0, j.full((2, 2), 5000.0), j.array([0, 1]))
    np.testing.assert_equal(np.asarray(s1.pos[:2]), np.asarray(s.pos[:2]))
    np.testing.assert_equal(np.asarray(s1.pos[2:]), np.asarray(m.nodes[m.dest[m.center, :2]]))


@pytest.mark.parametrize("mode", w.RELAY_MODES)
@pytest.mark.parametrize("limit", [70, 450])
def test_noma_against_scalar_service(mode, limit):
    m = maps.read("purdue")
    pos = np.array([[160, 200], [170, 165], [100, 250], [200, 600]], float)
    points = np.asarray(m.points[0], float)
    remain = np.linspace(10, limit, len(points))
    out = w.transmit(j.array(pos), j.array(points), j.array(remain), relay_mode=mode)
    dist = np.linalg.norm(pos[:, None] - points, axis=-1)
    near = dist.argsort(1)[:, :3]
    good = np.zeros(4)
    bad = np.zeros(4)
    credit = np.zeros(4)

    def gain(d):
        angle = np.rad2deg(np.arctan2(50, d))
        return (0.01 + 0.99 / (1 + 9.6 * np.exp(-0.16 * (angle - 9.6)))) / (d * d + 2500)

    hop = np.linalg.norm(pos[:2, None] - pos[2:], axis=-1)
    if mode == "exclusive":

        def distance(pair):
            return sum(np.hypot(hop[u, car], 50) for u, car in enumerate(pair))

        relay = min([(0, 1), (1, 0)], key=distance)
    else:
        relay = list(hop.argmin(1))
    np.testing.assert_array_equal(out[-1], relay)
    for u, index in enumerate(relay):
        car = index + 2
        width = 20.0 / (relay.count(index) if mode == "shared" else 1)
        noise = width * 1e6 * 5e-20
        for i, k in zip(near[u], near[car]):
            ground = 0.1 / max(dist[car, k], 1) ** 4
            a = 0.1 * gain(dist[u, i]) / (noise + 0.1 * gain(dist[u, k]))
            b = 3 * gain(hop[u, index]) / (noise + ground)
            for receiver, user, snr in [(u, i, min(a, b)), (car, k, ground / noise)]:
                rate = min(width * np.log2(1 + snr), remain[user])
                if snr >= 1:
                    remain[user] -= rate
                    good[receiver] += rate
                    credit[receiver] += rate
                else:
                    bad[receiver] += 1
                    credit[receiver] -= rate
    for actual, expected in zip(out[:4], [remain, good, credit, bad], strict=True):
        np.testing.assert_allclose(actual, expected, atol=2e-4)


def test_hidden_users_cannot_affect_observation():
    m = maps.read("NCSU", True)
    s = w.reset(m, jax.random.key(1), False)
    modified = m._replace(points=m.points.at[1:].set(0.0))
    for a, b in zip(w.features(m, s, 0), w.features(modified, s, 0), strict=True):
        np.testing.assert_array_equal(a, b)
    far = j.linalg.norm(m.points[0] - s.pos[0], axis=-1) > 900
    assert far.any()
    hidden = s._replace(load=j.where(far, 0.0, s.load))
    for a, b in zip(w.features(m, s, 0), w.features(m, hidden, 0), strict=True):
        np.testing.assert_array_equal(a, b)


def test_hybrid_likelihood_and_svo():
    b = j.full((2, 4), 2.0)
    theta = j.full((2, 2), 0.5)
    choice = j.array([0, 1])
    likelihood = ppo.logp(b, j.zeros((2, 20)), theta, choice)
    np.testing.assert_allclose(likelihood, [2 * np.log(1.5)] * 2 + [np.log(0.05)] * 2, atol=2e-5)
    adv = j.ones((3, 4, 4))
    np.testing.assert_allclose(ppo.mix(j.zeros((4, 2)), adv), 2**0.5 + 0.5, atol=1e-6)


def test_actor_and_angles_update():
    m = maps.read("NCSU")
    s, f = ppo.build(m, 31, 2, 2, True, True)
    new, loss = f(s, jax.random.key(11))
    assert np.isfinite(loss)
    for k in ["identity", "air", "score", "values"]:
        assert not np.array_equal(s[0][k], new[0][k])
    assert np.abs(new[2]).sum() > 0


@pytest.mark.parametrize("city", ["purdue", "NCSU"])
def test_every_finite_action_has_exact_directed_route(city):
    from hi.view import road_network

    m = maps.read(city)
    lines, path = road_network(city)
    assert len(lines) > len(m.nodes)
    nodes = np.asarray(m.nodes)
    for i, k in zip(*np.where(np.isfinite(np.asarray(m.length)))):
        j = int(m.dest[i, k])
        route = path(i, j)
        np.testing.assert_allclose([route[0], route[-1]], nodes[[i, j]], atol=0.1)
