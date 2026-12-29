"""Compare vectorized packet service against a scalar FIFO clock and area sum."""

import jax
import jax.numpy as j
import numpy as np
import pytest

from ucs import env, learn, model


@pytest.mark.parametrize("name", ["bj", "sf"])
def test_fifo_reference(name):
    w = env.City(name)
    stats, (start, (pos, _, last, idx, nums)) = jax.jit(learn.evaluate(w, "random", True))(
        None, jax.random.key(123), 250.0
    )
    stamps, arrived = np.asarray(w.stamps), np.asarray(w.arrived)
    points = np.asarray(w.points)
    prev = np.asarray(start.pos)
    area = np.zeros(w.n)
    served = np.zeros(w.n, int)
    seen = np.zeros(w.n)
    steps = np.zeros(w.n, int)
    violation = np.zeros(w.n)
    for t, p in enumerate(np.asarray(pos, dtype=float)):
        for i in range(env.AGENTS):
            clock = t * env.DT
            flight = round(np.linalg.norm(p[i] - prev[i]) / 20, 1)
            now = clock + flight
            d2 = ((p[i] - points) ** 2).sum(-1)
            allowed = (d2 < 240000) & (arrived[t] > served)
            for k in np.argsort(np.where(allowed, d2, np.inf), kind="stable")[:10]:
                if not allowed[k]:
                    break
                theta = np.arctan2(100.0, np.sqrt(d2[k]))
                loss = (
                    54.05
                    + 10 * np.log10(d2[k] + 10000)
                    - 19.9 / (1 + 4.88 * np.exp(-0.43 * (theta - 4.88)))
                )
                dt = 1 / (20 * np.log2(1 + 10 ** ((94 - loss) / 10)))
                for _ in range(min(50, arrived[t, k] - served[k])):
                    if now + dt >= clock + 20 or now <= stamps[k, served[k] + 1]:
                        break
                    gap = stamps[k, served[k] + 1] - stamps[k, served[k]]
                    area[k] += gap * (now - stamps[k, served[k] + 1]) + 0.5 * gap * gap
                    seen[k] = now
                    now += dt
                    served[k] += 1
        prev = p
        violation += (clock + 20 - seen) > 2000
        np.add.at(steps, np.asarray(idx[t]).flatten(), np.asarray(nums[t]).flatten())
        np.testing.assert_array_equal(served, steps)
        np.testing.assert_allclose(seen, np.asarray(last[t]), rtol=1e-5, atol=0.002)
    for k in range(w.n):
        while served[k] < arrived[-1, k]:
            gap = stamps[k, served[k] + 1] - stamps[k, served[k]]
            area[k] += gap * (4800.0 - stamps[k, served[k] + 1]) + 0.5 * gap * gap
            served[k] += 1
            if served[k] == arrived[-1, k]:
                area[k] += 0.5 * (4800.0 - stamps[k, served[k]]) ** 2
    weights = np.asarray(w.w, dtype=float)
    score = np.average(area / 96000.0 + violation / env.T * (24000 / w.n), weights=weights)
    np.testing.assert_allclose(stats["aoi"], area.mean() / 96000.0, rtol=1e-5)
    np.testing.assert_allclose(stats["weighted_bar"], score, rtol=1e-5)
    assert stats["emergency_time"] == violation.sum()


def test_mask_and_power():
    city = env.City("bj")
    state = city.reset(jax.random.key(0))
    state = state._replace(
        pos=state.pos.at[0].set(j.array([50.0, 50.0])), energy=state.energy.at[1].set(0.0)
    )
    mask = city.options(state)[1]
    assert not mask[0, 4] and mask[0, 5]
    assert mask[1].sum() == 1
    nxt, _, (_, _, amount, _, _) = city.step(state, j.array([4, 0, 9]), mask)
    np.testing.assert_allclose(nxt.pos[:2], state.pos[:2])
    assert amount[1] == amount[2] == 0
    poly = j.array([[[0, 0], [1, 0], [1, 1], [0, 1]]])
    assert env.intersects(j.array([-1, 0]), j.array([1, 2]), poly)
    assert not env.intersects(j.array([-1, 0]), j.array([-1, 2]), poly)


def test_behavior_and_memory():
    w = env.City("sf")
    params, _, _ = model.init(w, 5)
    s = w.reset(jax.random.key(2))
    inputs = model.observe(w, s)
    logits, _, mem = model.policy(params, inputs, model.memory())
    assert mem.shape == (3, 2, 20, 48)
    assert j.isfinite(logits).all()
    logits2, _, _ = model.policy(params, inputs, mem)
    assert not np.allclose(logits, logits2)
    rho = j.zeros((2, 1))
    target, adv = learn.vtrace(j.ones_like(rho), j.zeros((3, 1)), 0.9, rho)
    np.testing.assert_allclose(target[:, 0], [1.9, 1.0])
    np.testing.assert_allclose(adv, target)
    target, _ = learn.vtrace(j.ones_like(rho), j.zeros((3, 1)), 0.9, j.log(0.5) + rho)
    np.testing.assert_allclose(target[:, 0], [0.725, 0.5])
