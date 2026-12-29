from dataclasses import asdict

import jax.numpy as j
import numpy as np

from mcs.ec3.learn import GAMMA, Train, build, nstep
from mcs.ec3.policy import actor, make_actor, observe
from mcs.ec3.vision import image
from mcs.ec3.world import reset, scene
from mcs.edics import VARIANTS, settings


def test_matched_ablations():
    full = asdict(settings("full"))
    for name, changes in VARIANTS.items():
        assert asdict(settings(name)) == {**full, **changes}
    x = j.arange(5.)[:, None]
    one = nstep(x, x, x, 1)
    np.testing.assert_array_equal(one.ret, x)
    np.testing.assert_array_equal(one.nxt[:, 0], [1, 2, 3, 4, 4])
    np.testing.assert_allclose(one.discount, [GAMMA, GAMMA, GAMMA, GAMMA, 0])


def test_cnn_uses_own_position_not_other_terminals():
    points, s = j.asarray(scene()), reset()
    actor_net = make_actor(23, cnn=1)

    def decision(state):
        x, _ = observe(state, points)
        frames = image(state, points)
        assert frames.shape == (2, 9 * 9 * 3)
        return actor(actor_net, j.concatenate((x, frames), -1))

    before = decision(s)
    after = decision(s._replace(pos=s.pos.at[1].set(j.array([13., 9.]))))
    np.testing.assert_array_equal(before[0], after[0])
    assert not j.array_equal(before[1], after[1])


def test_uniform_replay_and_convolution_gradients():
    cfg = Train(rounds=2, worlds=1, batches=2, batch_size=16, history=2, cnn=1, alpha=0.)
    before, update = build(cfg)
    after, loss = update(before, j.asarray(scene()[None]), j.array(0))
    assert j.isfinite(loss).all()
    assert (after.priority[:500] == 1).all()
    assert (after.priority[500:] == 0).all()
    for old, new in zip(before.actor["conv"], after.actor["conv"]):
        assert j.any(old != new, axis=(1, 2, 3, 4)).all()
