"""Residual image encoder, LSTM, two policies and task-specific PopArt heads."""

import jax
import jax.numpy as j

from . import world

HIDDEN = 64
CELLS = 16


def init(key):
    keys = iter(jax.random.split(key, 20))

    def weight(dims, gain=1.0):
        fan = 1
        for n in dims[:-1]:
            fan *= n
        return jax.random.normal(next(keys), dims) * (gain / fan**0.5)

    def fc(inputs, outputs, gain=1.0):
        return weight((inputs, outputs), gain), j.zeros(outputs)

    return {
        "conv": (weight((3, 3, 6, 8)), weight((3, 3, 8, 8)), weight((3, 3, 8, 8))),
        "embed": fc(8 * 8 * 8, HIDDEN),
        "core": fc(HIDDEN * 2 + 51, 4 * HIDDEN),
        "action": fc(13, 32, 1.4),
        "context": fc(HIDDEN, 64),
        "score": fc(32, 1, 0.1),
        "policy": fc(HIDDEN, 50, 0.03),
        "baseline": fc(HIDDEN, 20, 0.1),
        "pixel": fc(HIDDEN, 2 * CELLS * 26, 0.1),
    }


def linear(layer, x):
    w, b = layer
    return x @ w + b


def observe(task, s, routed=False):
    geo = world.geometry(task, s)
    actions, valid = world.options(task, s, geo)
    if routed:
        from .routing import prior
        score = prior(task, s, geo, actions)
        actions = j.concatenate((actions, score[..., None]), axis=-1)
    return (world.image(task, s), actions, valid), geo


def conv(x, w, stride):
    return jax.lax.conv_general_dilated(
        x, w, (stride, stride), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )


def forward(p, hc, obs):
    frame, options, valid, previous = obs
    h, c = hc
    n = len(h)
    stem, a, b = p["conv"]
    x = conv(frame, stem, 2)
    x = x + conv(jax.nn.relu(conv(jax.nn.relu(x), a, 1)), b, 1)
    z = jax.nn.relu(linear(p["embed"], jax.nn.relu(x).reshape(n, -1)))
    gates = linear(p["core"], j.concatenate([z, previous, h], axis=-1))
    i, f, o, g = j.split(gates, 4, -1)
    c = jax.nn.sigmoid(f + 1) * c + jax.nn.sigmoid(i) * j.tanh(g)
    h = jax.nn.sigmoid(o) * j.tanh(c)
    context = linear(p["context"], h).reshape(n, 2, 1, 32)
    choices = j.tanh(context + linear(p["action"], options[..., :13]))
    logits = linear(p["score"], choices)[..., 0] + linear(p["policy"], h).reshape(n, 2, 25)
    if options.shape[-1] == 14:
        logits = options[..., 13] + 2 * j.tanh(logits)
    return (h, c), j.where(valid, logits, -1e8)


def pixel_q(p, h):
    out = linear(p["pixel"], h).reshape(*h.shape[:-1], 2, CELLS, 26)
    value, adv = out[..., :1], out[..., 1:]
    return value + adv - adv.mean(-1, keepdims=True)


def auxiliary(frames):
    changes = j.abs(j.diff(frames, axis=0))
    return (
        changes.reshape(*changes.shape[:2], 4, 4, 4, 4, 6)
        .mean(axis=(3, 5, 6))
        .reshape(*changes.shape[:2], CELLS)
    )


def previous(action, reward):
    return j.concatenate(
        (jax.nn.one_hot(action, 25).reshape(len(reward), 50), j.clip(reward, -1, 1)[:, None]), -1
    )


def initial(n):
    hidden = j.zeros((n, HIDDEN))
    return (hidden, hidden), j.zeros((n, 51))
