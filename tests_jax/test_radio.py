"""Independent link budget and contention checks for the optional radio."""

import math

import jax
import jax.numpy as j
import numpy as np

from mcs.radio import uplink


def test_single_uav_matches_kaist_link_budget():
    # Recompute the free-of-interference budget in scalar dBm.
    d = 200.0
    density = 30000 / (2100.207579 * 2174.930951)
    p = math.exp(-density * 0.5 * d * 0.4 / 118.7)
    log_range = math.log10(math.hypot(d, 118.7))
    loss = p * (84.64 + 15.5 * log_range + 0.12) + (1 - p) * (113.63 + 11.6 * log_range + 2.58)
    noise_dbm = -174 + 10 * math.log10(2.5e6) + 7
    expected = 2.5 * math.log2(1 + 10 ** ((20 + 5 - loss - noise_dbm) / 10))
    ok, speed = uplink(j.array([[d]]), j.array([[True]]), 1, "kaist")
    np.testing.assert_allclose(speed, expected, rtol=1e-5)
    assert bool(ok[0, 0]) and expected > 3.0


def test_full_overlap_and_silent_sources():
    # Indices 0 and 8 collide on the same channel. Index 1 is orthogonal.
    near = j.full((1, 9), 100.0)
    available = j.ones_like(near, dtype=bool)
    radio = jax.jit(jax.vmap(lambda mask: uplink(near, mask, 1, "sf")))
    ok, speed = radio(j.stack([available, available.at[0, 8].set(False)]))
    np.testing.assert_array_equal(ok[:, 0, 0], [False, True])
    np.testing.assert_array_equal(ok[:, 0, 1], [True, True])
    assert 0 < speed[0, 0, 0] < 2.5 < speed[1, 0, 0]
    assert speed[1, 0, 8] == 0 and not ok[1, 0, 8]


def test_interference_from_a_user_served_by_another_receiver():
    distance = j.full((2, 9), 100.0)
    possible = j.zeros_like(distance, dtype=bool).at[0, 0].set(True).at[1, 8].set(True)
    ok, speed = uplink(distance, possible, 1, "kaist")
    assert not ok.any()
    assert speed[0, 0] > 0 and speed[1, 8] > 0
    assert speed[0, 8] == speed[1, 0] == 0


def test_receiver_height_mask_and_rate_threshold():
    distance = j.array([[0.0, 200.0], [0.0, 200.0]])
    mask = j.array([[True, False], [True, False]])
    ok, speed = uplink(distance, mask, 1, "sf", min_mbps=100.0)
    assert j.isfinite(speed).all() and not ok.any()
    assert speed[1, 0] > speed[0, 0] > 0
    assert (speed[:, 1] == 0).all()


def test_scheduling_prioritizes_active_source_per_channel():
    from mcs.radio import schedule

    mask = j.ones((2, 11), bool).at[:, 9].set(False)
    priority = j.arange(11, dtype=j.float32).at[10].set(0)
    active = schedule(mask, priority)
    assert active[0].sum() == 8
    assert not active[0, 0] and active[0, 8]
    assert active[0, 1] and not active[0, 9]
    assert active[0, 2] and not active[0, 10]
