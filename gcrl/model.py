"""Two independent residual relation graphs, one for motion and one for value."""

import jax
import jax.numpy as j


def init(key, hidden=32, gated=False):
    def graph(key, out):
        keys = iter(jax.random.split(key, 10))

        def weight(m, n, scale=1.0):
            return jax.random.normal(next(keys), (m, n)) * (scale / m**0.5)

        def layer(m, n, scale=1.0):
            return weight(m, n, scale), j.zeros(n)

        def encode(n):
            return layer(n, 64), layer(64, hidden)

        return {
            "robot": encode(4),
            "human": encode(8),
            "affinity": weight(hidden, hidden),
            "conv": (weight(hidden, hidden), weight(hidden, hidden)),
            "readout": (layer(hidden, 64), layer(64, 64), layer(64, out, 0.05)),
        }

    a, b = jax.random.split(key)
    return {"value": graph(a, 1), "motion": graph(b, 3 if gated else 2)}


def mlp(x, params):
    for w, b in params[:-1]:
        x = jax.nn.relu(x @ w + b)
    w, b = params[-1]
    return x @ w + b


def graph(w, p, s):
    xy = s.pos / w.extent
    velocity = s.velocity / w.site.stride
    distances = j.linalg.norm(s.people[:, None] - s.pos, axis=-1) / w.site.stride
    nearest = distances.min(1)
    robot = j.column_stack([xy, s.energy / 359640, distances.min(0)])
    human = j.column_stack(
        [s.people / w.extent, velocity, j.log1p(s.age), s.age / 10, nearest, j.exp(-nearest)]
    )
    x = jax.nn.relu(j.concatenate([mlp(robot, p["robot"]), mlp(human, p["human"])]))
    # Reuse the same embedded Gaussian affinity in both residual graph layers.
    a = jax.nn.softmax((x @ p["affinity"]) @ x.T / x.shape[1] ** 0.5, axis=-1)
    for kernel in p["conv"]:
        x = x + jax.nn.relu((a @ x) @ kernel)
    return x


def value(w, p, s):
    x = graph(w, p, s)
    return mlp(x[: w.c.drones], p["readout"]).mean()


def motion(w, p, s):
    x = graph(w, p, s)
    # Predict a displacement. The limited view has no access to future headings.
    flow = mlp(x[w.c.drones :], p["readout"])
    if flow.shape[-1] == 3:
        # Damp displacement recursively when recent observed motion is small.
        # A soft floor allows a previously static participant to start moving.
        speed = j.linalg.norm(s.velocity, axis=-1, keepdims=True) / w.site.stride
        limit = 0.025 + 0.5 * j.minimum(speed, 1.0)
        gain = jax.nn.sigmoid(flow[:, 2:])
        flow = limit * gain * j.tanh(flow[:, :2])
    return j.clip(s.people + w.site.stride * flow, 0, w.extent)
