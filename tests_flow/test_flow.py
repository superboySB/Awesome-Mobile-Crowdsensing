import jax
import jax.numpy as j
import numpy as np

from flow.__main__ import metrics, split
from flow.model import flows, forecast, frames, initial, objective


def test_inbound_outbound_counts_conserve_movers():
    xy = np.array([[[4, 5], [2, 2], [2, 2]], [[4, 5], [2, 3], [2, 3]]])
    f = flows(xy, np.array([32, 32]))
    assert f[0, 28, 2, 0] == 2 and f[0, 29, 2, 1] == 2
    assert f.sum() == 4
    for city in ["sf", "kaist"]:
        f = frames(city)
        assert f.shape == (120, 32, 32, 2)
        np.testing.assert_equal(f[..., 0].sum((1, 2)), f[..., 1].sum((1, 2)))


def test_chronological_partitions_are_separate():
    x = np.broadcast_to(np.arange(120)[:, None, None, None], (120, 32, 32, 2))
    a, b, c = split(x)
    assert (len(a), len(b), len(c)) == (64, 16, 16)
    assert a.max() < b.min() and b.max() < c.min()
    assert c[-1, -1].min() == 119
    assert metrics(c[:, 4:], c[:, 4:])["rmse"] == 0


def test_attention_is_normalized_and_trainable():
    x = j.array(split(frames("sf"))[0][:2])
    p = initial(7)

    def check(p):
        y, alpha = forecast(p, x[:, :4])
        return objective(y, x[:, 4:]), (y, alpha)

    (_, (y, alpha)), grad = jax.jit(jax.value_and_grad(check, has_aux=True))(p)
    assert y.shape == x[:, 4:].shape and np.min(y) >= 0
    np.testing.assert_allclose(alpha.sum(-1), 1, atol=1e-6)
    assert np.max(np.abs(grad["weights"])) > 0
    assert np.max(np.abs(grad["gates"][0])) > 0


def test_calibration_only_needs_observed_prefix():
    from flow.__main__ import calibrate

    x = frames("sf")
    _, valid, test = split(x)
    past = test[:, :4]
    y, beta = calibrate(x[:72], valid, past)
    test[:, 4:] = 0
    again, b = calibrate(x[:72], valid, past)
    np.testing.assert_array_equal(y, again)
    np.testing.assert_array_equal(beta, b)
    assert y.shape == (16, 5, 32, 32, 2) and np.isfinite(y).all()


def test_adaptive_anchors_require_prior_and_preserve_attention():
    import pytest

    tr, _, _ = split(frames("sf"))
    history = tr[:2, :4]
    p = initial(3, True)
    with pytest.raises(ValueError):
        forecast(p, history)
    prior = history.mean(1)
    pred, alpha = forecast(p, history, prior=prior)
    assert np.isfinite(pred).all() and (pred >= 0).all()
    np.testing.assert_allclose(alpha.sum(-1), 1.0, atol=1e-6)
    assert np.max(abs(pred - forecast(p, history, prior=prior, density=True)[0])) > 1e-5


def test_sf_rolling_playback_continuity():
    from pathlib import Path

    from mcs.verify import verify

    verify(Path("showcase"))
