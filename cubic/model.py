"""Independent recurrent Gaussian actors and critics, vectorized over six aircraft."""

import jax
import jax.numpy as j
import numpy as np

from .env import A

DEPTH = 4
PATCH = 3
AREA = 16


def init(seed):
    rng = np.random.default_rng(seed)

    def layer(n, m, gain=1.0):
        return j.asarray(rng.normal(scale=gain / np.sqrt(n), size=(A, n, m)), j.float32), j.zeros((A, m))

    return {
        "local": layer(500, 9 * 8),
        "read": layer(16 * DEPTH, 9 * 8),
        "context": layer(16 * DEPTH, 9 * 8),
        "query": layer(9 * 16, 9 * DEPTH),
        "write": layer(9 * 8, 9 * DEPTH),
        "gates": layer(9 * DEPTH * 2, 3 * DEPTH),
        "out": layer(9 * 24, 64, 1.4),
        "actor": layer(64, 2, 0.03),
        "critic": layer(64, 1),
        "logstd": j.full((A, 2), -0.55),
    }


def dense(layer, x):
    w, b = layer
    return j.einsum("bai,aio->bao", x.reshape(*x.shape[:2], -1), w) + b


def correlate(query, memory):
    """3 x 3 cross correlation with a different kernel per world and aircraft."""
    m = j.pad(memory, ((0, 0), (0, 0), (1, 1), (1, 1), (0, 0)))
    return sum(
        (m[:, :, x : x + AREA, y : y + AREA] * query[:, :, x, y, None, None]).sum(-1, keepdims=True)
        for x in range(3)
        for y in range(3)
    )


def write(layer, x, h, loc):
    """Run the gated convolution only on the masked patch (zero-padded outside)."""
    b, a = j.indices(x.shape[:2])
    dx, dy = j.indices((3, 3))
    coord = (
        b[..., None, None],
        a[..., None, None],
        loc[..., 0, None, None] + dx,
        loc[..., 1, None, None] + dy,
    )
    old = h[coord]
    both = j.concatenate((x, old), -1)
    m = j.pad(both, ((0, 0), (0, 0), (1, 1), (1, 1), (0, 0)))
    windows = j.stack([m[:, :, i : i + 3, k : k + 3] for i in range(3) for k in range(3)], -2)
    w, bias = layer
    w = w.reshape(A, 9, 2 * DEPTH, 3 * DEPTH)
    gi = j.einsum("baxyrc,arcd->baxyd", windows[..., :DEPTH], w[:, :, :DEPTH]) + bias[:, None, None]
    gh = j.einsum("baxyrc,arcd->baxyd", windows[..., DEPTH:], w[:, :, DEPTH:])
    r, z = j.split(jax.nn.sigmoid((gi + gh)[..., : 2 * DEPTH]), 2, -1)
    candidate = j.tanh(gi[..., 2 * DEPTH :] + r * gh[..., 2 * DEPTH :])
    return h.at[coord].set(z * old + (1 - z) * candidate)


def memory(batch):
    return j.zeros((batch, A, AREA, AREA, DEPTH))


def compress(image):
    """Low-pass into 10 x 10 cells. Sum sparse events within each cell."""
    batch = image.shape[0]
    return image.reshape(batch, A, 10, 2, 10, 2, 5).sum((3, 5)) * j.array([0.25, 1.0, 1.0, 0.05, 0.25])


def policy(p, mem, obs):
    crop, loc = obs

    def read(layer, m):
        small = m.reshape(m.shape[0], A, 4, 4, 4, 4, DEPTH).mean((3, 5))
        return j.tanh(dense(layer, small) * 4.0)

    x = j.tanh(dense(p["local"], crop))
    r = read(p["read"], mem)
    q = j.tanh(dense(p["query"], j.concatenate((x, r), -1))).reshape(*x.shape[:2], 3, 3, DEPTH)
    c = read(p["context"], correlate(q, mem) * mem)
    hidden = j.tanh(dense(p["out"], j.concatenate((x, r, c), -1)))
    mean = j.tanh(dense(p["actor"], hidden))
    value = dense(p["critic"], hidden)[..., 0]
    patch = j.tanh(dense(p["write"], x)).reshape(*x.shape[:2], 3, 3, DEPTH)
    return write(p["gates"], patch, mem, loc), (mean, value)


def logprob(p, mean, action):
    scale = j.tanh(p["logstd"])
    return (-0.5 * ((action - mean) * j.exp(-scale)) ** 2 - scale - 0.5 * np.log(2 * np.pi)).sum(-1)
