"""Edics' local data, obstacles and visit density around the terminal."""

import jax
import jax.numpy as j

from mcs.policy import network

from .world import legal

SIDE = 9
PIXELS = SIDE**2 * 3


def image(s, points):
    """Three channels per half-cell. Overlapping point deposits are summed."""
    centers = (j.indices((SIDE, SIDE)).reshape(2, -1).T - SIDE // 2) * .5

    def patch(pos):
        index = j.floor((points[:, :2] - pos) * 2 + SIDE / 2).astype(j.int32)
        inside = ((index >= 0) & (index < SIDE)).all(-1)
        idx = j.clip(SIDE * index[:, 0] + index[:, 1], 0, SIDE**2 - 1)
        values = j.bincount(idx, weights=inside * s.remaining * points[:, 2] / 5, length=SIDE**2)
        visits = j.bincount(idx, weights=inside * s.visits / 5, length=SIDE**2)
        return j.stack((values, ~legal(pos + centers), j.log1p(visits)), -1).ravel()
    return jax.vmap(patch)(s.pos)


def init(key, width):
    k0, k1, k2 = jax.random.split(key, 3)
    init_filter = jax.nn.initializers.glorot_uniform()
    return {"conv": (init_filter(k0, (3, 3, 3, 8)), init_filter(k1, (3, 3, 8, 8))),
            "mlp": network(k2, (width + 8, 64, 64, 2))}


def encode(net, obs):
    inputs = obs[..., :-PIXELS]
    feat = obs[..., -PIXELS:].reshape((-1, SIDE, SIDE, 3))
    for kernel in net["conv"]:
        feat = jax.nn.relu(jax.lax.conv_general_dilated(
            feat, kernel, (2, 2), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")))
    # 9x9 -> 4x4 -> 1x1
    return j.concatenate((inputs, feat.reshape((*obs.shape[:-1], 8))), axis=-1)
