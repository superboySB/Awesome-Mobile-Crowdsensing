"""Three-dimensional convolutions and residual relational multi-head attention."""

import jax
import jax.numpy as j

from .scene import ACTIONS

CELLS = 18
WIDTH = 32
HIDDEN = 64


def init(key, drones, gain_bias=0.0):
    keys = iter(jax.random.split(key, 18))

    def kernel(dims, scale=1.0):
        fan = 1
        for n in dims[:-1]:
            fan *= n
        return jax.random.normal(next(keys), dims) * (scale / fan**0.5)

    def fc(m, n, g=1.0):
        return kernel((m, n), g), j.zeros(n)

    params = {
        "conv": (kernel((3, 3, 3, 3, 8), 1.4), kernel((3, 3, 3, 8, WIDTH), 1.4)),
        "qkv": fc(WIDTH, WIDTH * 3),
        "project": fc(WIDTH, WIDTH),
        "embed": fc(CELLS * WIDTH, HIDDEN),
        "actor": fc(HIDDEN, drones * ACTIONS, 0.05),
        "critic": fc(HIDDEN, 1),
        "gate": fc(HIDDEN, drones * WIDTH),
        "candidate": fc(9, WIDTH, 1.5),
        "score": fc(WIDTH, 1, 0.1),
        "pc": fc(HIDDEN, drones * CELLS * (ACTIONS + 1), 0.1),
    }
    if gain_bias:
        params["shortcut"] = j.array([gain_bias, 0.2, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0, 0.0], j.float32)
    return params


def linear(p, x):
    w, b = p
    return x @ w + b


def attention(p, x, heads):
    """Upstream defaults to triangular masking and unscaled attention logits."""
    n, seq, width = x.shape
    qkv = linear(p["qkv"], x).reshape(n, seq, 3, heads, width // heads)
    q, k, v = qkv.transpose(2, 0, 3, 1, 4)
    logits = q @ j.swapaxes(k, -1, -2)
    weights = jax.nn.softmax(j.where(j.tri(seq, dtype=bool), logits, -1e8), axis=-1)
    mixed = (weights @ v).transpose(0, 2, 1, 3).reshape(n, seq, width)
    return x + linear(p["project"], mixed)


def forward(p, obs, heads):
    image, x, valid = obs
    n, d = x.shape[:2]
    for kernel, stride in zip(p["conv"], ((2, 2, 1), (2, 2, 2))):
        image = jax.nn.relu(
            jax.lax.conv_general_dilated(
                image, kernel, stride, "SAME", dimension_numbers=("NDHWC", "DHWIO", "NDHWC")
            )
        )
    cells = image.reshape(n, CELLS, WIDTH)
    if heads:
        cells = attention(p, cells, heads)
    z = j.tanh(linear(p["embed"], cells.reshape(n, -1)))
    logits = linear(p["actor"], z).reshape(n, d, ACTIONS)
    gate = linear(p["gate"], z).reshape(n, d, 1, WIDTH)
    candidates = j.tanh(gate + linear(p["candidate"], x))
    logits = logits + linear(p["score"], candidates)[..., 0]
    if "shortcut" in p:
        logits += x @ p["shortcut"]
    return j.where(valid, logits, -1e8), linear(p["critic"], z)[:, 0], z


def pixel(p, h, drones):
    q = linear(p["pc"], h).reshape(*h.shape[:-1], drones, CELLS, ACTIONS + 1)
    a = q[..., 1:]
    return q[..., :1] + a - a.mean(-1, keepdims=True)


def changes(images):
    diff = j.abs(j.diff(images, axis=0))
    pooled = diff.reshape(*diff.shape[:2], 3, 4, 3, 4, 2, 2, 3).mean((3, 5, 7, 8))
    return pooled.reshape(*diff.shape[:2], CELLS)
