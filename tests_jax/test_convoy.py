"""Geometry and controller checks on actual rollout keys."""

import jax
import jax.numpy as j
import numpy as np
import pytest

from mcs import deployment, episode, policy
from mcs.world import Config, World


def test_geometric_limit_replays_the_same_calls_and_vehicle_starts():
    w = World(
        Config(road=True, road_map=2, drones=3, cars=2, horizon=9, interval=3, limit=5, dispatch="relay")
    )
    keys = episode.paired_keys(11224, 3)
    reported = deployment.bound(w, keys)
    actual = []
    for key in keys:
        _, (start, _, _) = episode.evaluate(w, "hold", trace=True)(None, key)
        reachable = np.isfinite(np.asarray(w.road_steps)[start.node]).any(0)
        distances = np.linalg.norm(np.asarray(w.map.nodes)[reachable, None] - start.events, axis=-1)
        actual.extend(distances.min(0) <= w.c.relay + w.radius[0])
    assert np.mean(actual) == reported["reachable"]


def test_graph_dispatch_tracks_own_component_and_hides_future_events():
    w = World(
        Config(
            road=True,
            road_map=2,
            drones=3,
            cars=4,
            horizon=12,
            limit=8,
            charging=True,
            interval=4,
            dispatch="relay",
            staging="coverage",
        )
    )
    start = w.reset(jax.random.key(30))
    assert np.all(w.station_distance(start.pos[3:]) > 100)
    state = start._replace(t=j.array(5))
    assigned, goal = policy.relay_dispatch(w, state)
    travel = w.road_steps[state.node[:, None], goal]
    assert np.all(np.isfinite(travel))
    assert np.all(assigned.sum(1) <= 1)
    assert np.all(assigned[:3].sum(0) <= 1)
    assert np.all(assigned[3:].sum(0) <= 1)
    assert not assigned[:, 6:].any()
    assert assigned.any()
    altered = state._replace(events=state.events.at[6:].set(0))
    options = w.options(state)
    np.testing.assert_array_equal(policy.observe(w, state, options), policy.observe(w, altered, options))
    empty = state._replace(energy=state.energy.at[3:].set(0))
    assert not policy.relay_dispatch(w, empty)[0].any()


def test_battery_return_uses_the_real_environment_mask_and_pad():
    w = World(Config(drones=1, cars=1, pd=True, charging=True, reserve=True, interval=0))
    s = w.reset(jax.random.key(0))
    s = s._replace(
        pos=s.pos.at[0].set(w.stations[0] + j.array([240.0, 0.0])), energy=j.array([15000.0, 28000.0])
    )
    options = w.options(s)
    mask = policy.control_mask(w, s, options)
    assert np.all(mask <= options[1])
    assert np.all(mask.sum(-1) == 1)
    assert mask[0, 2] and mask[1, 0]
    s, *_ = w.advance(s, mask.argmax(-1), options)
    assert w.station_distance(s.pos[0]) <= 100
    dock = policy.control_mask(w, s, w.options(s))
    assert dock[0, 0] and dock[0].sum() == 1
    after, *_ = w.advance(s, dock.argmax(-1))
    assert after.energy[0] == s.energy[0] + 22500
    assert np.all(after.pos[0] == s.pos[0])


@pytest.mark.parametrize(
    "options",
    [
        {"dispatch": "relay"},
        {"dispatch": "other"},
        {"reserve": True},
        {"reserve": True, "pd": True, "charging": True, "city": "sf"},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        Config(**options)


def test_battery_accounting_includes_actual_charge_and_holds():
    w = World(
        Config(
            drones=1,
            cars=1,
            pd=True,
            reserve=True,
            charging=True,
            interval=0,
            limit=4,
            horizon=20,
            jitter=0,
            battery=30000.0,
        )
    )
    stats, tape = jax.jit(episode.evaluate(w, trace=True))(policy.actor(7), jax.random.key(21))
    initial, step, (states, _, _, _) = tape
    net = (initial.energy - states.energy[-1]).sum() * 0.001
    np.testing.assert_allclose(stats["energy"] - stats["recharged"], net, atol=1e-4)
    assert stats["charging"] > 0
    assert (states.energy <= w.c.battery).all()
    assert stats["depleted"] == (states.energy[-1] <= 0).sum()
    assert (step["recharged"] >= 0).all()


def test_peer_feature_excludes_self_and_records_version(tmp_path):
    from mcs.train import load, save

    w = World(Config(drones=2, cars=0, limit=5, interval=0, peers=True))
    legacy = World(Config(drones=2, cars=0, limit=5, interval=0))
    state = w.reset(jax.random.key(31))._replace(pos=j.array([[1000.0, 1000.0], [1400.0, 1000.0]]))
    options = w.options(state)
    corrected = policy.observe(w, state, options)
    original = policy.observe(legacy, state, options)
    assert float(original[0, 0, 6]) < 1e-5
    assert float(corrected[0, 0, 6]) == pytest.approx(1.0)
    assert float(corrected[0, 1, 6]) == pytest.approx(130 / 400)
    np.testing.assert_allclose(j.delete(corrected, 6, -1), j.delete(original, 6, -1))
    checkpoint = tmp_path / "actor.npz"
    save(checkpoint, policy.actor(1), peers=True)
    load(checkpoint, peers=True)
    with pytest.raises(ValueError, match="Peer feature"):
        load(checkpoint, peers=False)
