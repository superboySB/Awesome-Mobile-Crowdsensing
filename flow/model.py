"""Four input frames, five autoregressive predictions. NHWC throughout."""

import jax
import jax.numpy as j
import numpy as np

from mcs.data import load_scene


def frames(city):
    scene = load_scene(city)
    return flows(scene.xy, scene.extent)


def flows(xy, extent):
    cells = np.clip(np.floor(xy / extent * 32).astype(int), 0, 31)
    u, v = cells[:-1], cells[1:]
    step, person = np.nonzero((u != v).any(-1))
    out = np.zeros((len(u), 32, 32, 2), np.float32)
    for k, target in enumerate([v, u]):
        x, y = target[step, person].T
        np.add.at(out, (step, 31 - y, x, k), 1)
    return out


def initial(seed, adaptive=False):
    keys = iter(jax.random.split(jax.random.key(seed), 32))

    def layer(a, b, k=3):
        return jax.nn.initializers.glorot_uniform()(next(keys), (k, k, a, b)), j.zeros(b)

    def W():
        return jax.nn.initializers.glorot_uniform()(next(keys), (256, 256))

    params = {
        "encoder": [layer(2, 8), layer(8, 8), layer(8, 8), layer(8, 8), layer(8, 4, 1)],
        "gates": layer(8, 16),
        "weights": j.stack([W() for _ in range(4)]),
        "query": W(),
        "context": W(),
        "decoder": [layer(4, 8, 1), layer(8, 8), layer(8, 8), layer(8, 8), layer(8, 2)],
        "bias": j.array(-3.5),
        "skip": j.array(0.2),
    }
    if adaptive:
        params["mix"] = j.tile(j.array([0.75, 0.10, 0.10, 0.0, 0.05, 0.0]), (5, 1))
    return params


def conv(x, layer, stride=1, transpose=False):
    kernel, bias = layer
    op = jax.lax.conv_transpose if transpose else jax.lax.conv_general_dilated
    return op(x, kernel, (stride, stride), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + bias


def step(p, state, frame):
    x = frame
    for layer, stride in zip(p["encoder"], [2, 1, 2, 1, 1]):
        x = jax.nn.silu(conv(x, layer, stride))
    h, c = state
    i, f, o, z = j.split(conv(j.concatenate((x, h), -1), p["gates"]), 4, -1)
    c = c * jax.nn.sigmoid(f + 1) + jax.nn.sigmoid(i) * j.tanh(z)
    h = jax.nn.sigmoid(o) * j.tanh(c)
    return (h, c), h.reshape(len(h), 256)


def forecast(p, past, attention=True, prior=None, density=False):
    h = j.zeros((len(past), 8, 8, 4))
    state, encoded = jax.lax.scan(lambda s, x: step(p, s, x), (h, h), j.swapaxes(past, 0, 1))

    if "mix" in p:
        if prior is None:
            raise ValueError("Adaptive forecast needs a training-period prior")
        avg = past.mean(1)
        last = past[:, -1]
        static = j.broadcast_to(prior, last.shape)
        anchors = j.stack(
            (static, avg, last, static[..., ::-1], avg[..., ::-1], last[..., ::-1]), axis=-1
        )

    def predict(carry, horizon):
        state, x = carry
        state, q = step(p, state, x)
        score = j.einsum("bd,tdk,tbk->bt", q, p["weights"], encoded)
        weights = jax.nn.softmax(score) if attention else jax.nn.one_hot(j.full(len(past), 3), 4)
        summary = j.einsum("bt,tbd->bd", weights, encoded)
        ctx = j.tanh(q @ p["query"] + summary @ p["context"]).reshape(h.shape)
        for i, (layer, stride) in enumerate(zip(p["decoder"], [1, 2, 1, 1, 2])):
            ctx = conv(ctx, layer, stride, True)
            if i != 4:
                ctx = jax.nn.silu(ctx)
        # A nonnegative intensity plus a fitted short-term persistence residual.
        if "mix" in p:
            # Horizon-specific persistence and reversal plus a bounded, signed residual.
            scale = 0.12 * j.tanh(static + avg + 0.02) if density else 0.12
            estimate = anchors @ p["mix"][horizon] + scale * j.tanh(ctx)
            slope = 500.0 if density else 50.0
            prediction = jax.nn.softplus(slope * estimate) / slope
        else:
            prediction = jax.nn.softplus(ctx + p["bias"]) + jax.nn.sigmoid(p["skip"] - 2) * past.mean(1)
        return (state, prediction), (prediction, weights)

    _, (future, alpha) = jax.lax.scan(predict, (state, j.zeros_like(past[:, 0])), j.arange(5))
    return future.swapaxes(0, 1), alpha.swapaxes(0, 1)


def objective(pred, y):
    delta = pred - y
    return j.mean(delta**2) + 0.03 * j.mean(j.abs(delta) / (1 + y))
