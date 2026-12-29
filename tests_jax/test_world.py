"""Regression cases in metres and slots with hand-computable expected results."""

import jax
import jax.numpy as j
import numpy as np
import pytest

from mcs import policy
from mcs.data import Scene
from mcs.world import Config, World, crosses


def _case(*, targets=((1000, 1000),), zones=(), **settings):
    cfg = Config(**{"drones": 1, "cars": 0, "jitter": 0, "horizon": 4, **settings})
    n = len(targets)
    scene = Scene(
        xy=np.tile(np.array(targets, np.float32), (cfg.horizon + 1, 1, 1)),
        extent=np.full(2, 2000, np.float32),
        arrivals=np.ones((cfg.horizon, n), bool),
        weights=np.ones(n, np.float32),
        bounds=np.array([[0.0, 0.0], [1.0, 1.0]]),
        zones=np.reshape(np.array(zones, np.float32), (-1, 4)),
        nodes=np.array([[1000, 1000]], np.float32),
        neighbors=np.zeros((1, 9), np.int32),
        edges=np.zeros((0, 2), np.int32),
    )
    world = World(cfg, scene)
    return world, world.reset(jax.random.key(81))


def test_no_fly_segments_and_invalid_action_fallback():
    # A thin box between two legal endpoints must block an entire flight.
    w, s = _case(cars=1, zones=[(1050, 980, 1060, 1020)])
    _, mask, _ = w.options(s)
    assert not mask[0, 1] and mask[1, 1] and mask[:, 0].all()
    end = w.advance(s, j.array([1, 1]))[0]
    np.testing.assert_allclose(end.pos, [[1000, 1000], [1120, 1000]])
    assert crosses(j.array([1040, 970]), j.array([1050, 980]), w.map.zones)
    assert not crosses(j.array([1040, 970]), j.array([1070, 970]), w.map.zones)
    s = s._replace(pos=j.full_like(s.pos, 5.0))
    assert not w.options(s)[1][:, 2].any()
    for action in ([-1, 9], [2, 4]):
        end = w.advance(s, j.array(action))[0]
        np.testing.assert_array_equal(end.pos, s.pos)
        assert (end.energy < s.energy).all()


def test_pd_motion_uses_previous_velocity_and_speed_limit():
    w, s = _case(pd=True)
    first = w.advance(s, j.array([1]))[0]
    second = w.advance(first, j.array([1]))[0]
    reverse = w.advance(first, j.array([2]))[0]
    assert 0 < second.velocity[0, 0] < first.velocity[0, 0] <= 18
    assert float(reverse.velocity[0, 0]) == pytest.approx(-18)
    np.testing.assert_array_equal(w.advance(first, j.array([0]))[0].velocity, 0)


def test_road_actions_follow_neighbor_table():
    w = World(Config(cars=1, drones=0, road=True, horizon=2, limit=3))
    s = w.reset(jax.random.key(99))
    node = int(s.node[0])
    neighbors = w.map.neighbors[node]
    legal = neighbors != node
    np.testing.assert_array_equal(w.options(s)[1][0], legal.at[0].set(True))
    action = int(np.flatnonzero(legal)[0])
    nxt = w.advance(s, j.array([action]))[0]
    assert nxt.node[0] == neighbors[action]
    np.testing.assert_array_equal(nxt.pos[0], w.map.nodes[neighbors[action]])
    assert float(j.linalg.norm(nxt.velocity[0])) <= 8.001


def test_depletion_disables_service_and_charging_restores_it():
    w, s = _case(charging=True, targets=[(1270, 1000)])
    flat = s._replace(energy=j.zeros_like(s.energy), pos=j.array([[1270.0, 1000.0]]))
    assert w.options(flat)[1].sum() == 1
    dead, _, _, stats, links, _ = w.advance(flat, j.array([2]))
    np.testing.assert_array_equal(dead.pos, flat.pos)
    assert stats["alive"] == 0 and stats["energy"] == 0 and not links.any()
    docked = flat._replace(pos=s.pos)
    charged, _, _, stats, _, _ = w.advance(docked, j.array([0]))
    assert charged.energy[0] == 22500 and stats["connected"] == 0
    powered, _, _, _, links, _ = w.advance(charged, j.array([1]))
    assert 0 < powered.energy[0] < charged.energy[0] and links[0, 0]
    assert w.advance(s, j.array([0]))[0].energy[0] == w.c.battery


def test_nearest_live_relay_gets_credit_without_counting_an_extra_sample():
    w, s = _case(cars=2)
    pos = j.array([[1000.0, 1000.0], [1300.0, 1000.0], [1500.0, 1000.0]])
    s = s._replace(pos=pos, energy=s.energy.at[1].set(0))
    action = j.zeros(3, j.int32)
    _, _, local, stats, links, relay = w.advance(s, action)
    np.testing.assert_array_equal(relay, [[False, True]])
    assert links[0, 0] and links.sum() == stats["collected"] == 1
    assert local[0] == local[2] > 0 and local[1] == 0
    lost = s._replace(pos=pos.at[2, 0].add(1.0))
    end, _, _, _, links, relay = w.advance(lost, action)
    assert not links.any() and not relay.any() and end.age[0] == 2


def test_san_francisco_per_receiver_radius_and_direct_mode():
    w, s = _case(city="sf", cars=1, relay=0.0)
    # The car is closer but outside 250 m. A direct UAV can deliver from 500 m.
    s = s._replace(pos=j.array([[500.0, 1000.0], [1251.0, 1000.0]]))
    links = w.advance(s, j.array([0, 0]))[4]
    np.testing.assert_array_equal(links, [[True], [False]])


def test_arrivals_and_trajectory_use_end_of_slot_without_duplicate_delivery():
    w, s = _case()
    # A sample arrives out of reach, is delivered one step later and ages.
    w.map = w.map._replace(
        xy=w.map.xy.at[1, 0, 0].set(1450),
        arrivals=j.array([[True], [False], [False], [True]]),
    )
    for age, collected in [(2, 0), (2, 1), (3, 0), (1, 1)]:
        s, _, _, stats, links, _ = w.advance(s, j.array([0]))
        assert s.age[0] == age
        assert stats["collected"] == links.sum() == collected


def test_emergency_hidden_until_release_and_served_once():
    w, s = _case(interval=2)
    near = s._replace(events=s.pos)
    far = s._replace(events=s.pos + 750)
    for _ in range(2):
        options = w.options(near)
        np.testing.assert_array_equal(policy.observe(w, near, options), policy.observe(w, far, options))
        near, reward, _, stats, links, _ = w.advance(near, j.array([0]))
        far, other_reward, *_ = w.advance(far, j.array([0]))
        assert reward == other_reward and stats["pending"] == 0 and not links[0, -1]
    assert w.pending(near)[0] == 1
    served, _, _, stats, links, _ = w.advance(near, j.array([0]))
    assert stats["replies"] == 1 and links[0, -1] and served.wait[0] == 1
    end, _, _, stats, links, _ = w.advance(served, j.array([0]))
    assert stats["replies"] == 0 and not links[0, -1] and end.wait[0] == 1
    for _ in range(2):
        far = w.advance(far, j.array([0]))[0]
    assert far.wait[0] == 2 and far.served[0] == 0


def test_unreleased_and_completed_requests_do_not_interfere():
    # Source zero and the first emergency (column 8) reuse the same channel.
    w, s = _case(interval=2, radio="sinr", targets=[(1000, 1000)] * 8)
    s = s._replace(events=s.pos)
    stay = j.array([0])
    assert w.advance(s, stay)[4][0, 0]
    active = s._replace(t=w.when[0])
    assert not w.advance(active, stay)[4][0, 0]
    done = active._replace(served=j.ones_like(s.served))
    assert w.advance(done, stay)[4][0, 0]


def test_dispatch_keeps_first_assignment_when_others_have_no_jobs():
    w, s = _case(drones=2, interval=1)
    s = s._replace(
        pos=j.array([[1000.0, 1000.0], [1200.0, 1000.0]]),
        events=j.array([[1050.0, 1000.0], [1100.0, 1000.0], [1500.0, 1000.0]]),
        t=j.array(1),
    )
    assigned = policy.dispatch(w, s)
    assert assigned[0, 0] and assigned.sum() == 1
    busy = policy.dispatch(w, s._replace(t=j.array(3)))
    assert busy.sum() == 2 and busy.sum(0).max() == busy.sum(1).max() == 1
    dead = policy.dispatch(w, s._replace(energy=s.energy.at[0].set(0)))
    assert dead[1, 0] and dead.sum() == 1


@pytest.mark.parametrize(("drones", "cars"), [(0, 1), (1, 0), (2, 3)])
def test_policy_masks_and_team_sizes(drones, cars):
    w, s = _case(drones=drones, cars=cars, interval=0)
    s = s._replace(pos=j.zeros_like(s.pos))
    options = w.options(s)
    obs = policy.observe(w, s, options)
    assert obs.shape == (drones + cars, 9, policy.WIDTH) and j.isfinite(obs).all()
    assert not w.e
    mask = options[1]
    actor = policy.actor(3)
    noise = j.where(mask, 0.0, 100.0)
    for name in ("hold", "random", "greedy", "learned"):
        action = policy.decide(name, actor, obs, mask, noise)
        assert mask[j.arange(w.c.agents), action].all()
        assert w.advance(s, action, options)[-1].shape == (drones, cars)
