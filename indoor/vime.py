"""Variational transition model and per-sample diagonal Fisher novelty."""

import jax
import jax.numpy as j
import numpy as np

PRIOR = 0.1


def init(seed):
    rng = np.random.default_rng(seed)

    def layer(n, m):
        mean = j.asarray(rng.normal(scale=0.1, size=(n + 1, m)), j.float32)
        return mean, j.full_like(mean, -3.5)

    return layer(31, 50), layer(50, 50), layer(50, 3)


def inputs(before, action, after):
    scale = j.array([1.0, 20.0, 20.0])
    state = before / j.array([1.0, 1000.0, 1000.0])
    return j.concatenate((state, jax.nn.one_hot(action, 28)), -1), (after - before) / scale


def sample(p, key, x):
    history = []
    for i, ((mu, logstd), k) in enumerate(zip(p, jax.random.split(key, len(p)), strict=True)):
        eps = jax.random.normal(k, mu.shape)
        w = mu + j.exp(logstd) * eps
        aug = j.concatenate((x, j.ones_like(x[..., :1])), -1)
        y = aug @ w
        x = jax.nn.relu(y) if i < len(p) - 1 else y
        history.append((aug, w, eps, logstd))
    return x, history


def objective(p, key, x, y):
    prediction, _ = sample(p, key, x)
    kl = sum((j.log(PRIOR) - s + 0.5 * (mu**2 + j.exp(2 * s)) / PRIOR**2 - 0.5).mean() for mu, s in p)
    return ((prediction - y) ** 2).mean() + 0.001 * kl


def information(p, key, x, y):
    """Fisher norm without constructing a full gradient array per transition.

    With sampled weights mu + exp(s)*epsilon, dL/dmu is the outer product
    of augmented input and backpropagated error. dL/ds additionally contains
    exp(s)*epsilon. Contract squares with diagonal factors 1/var, .5/var^2.
    """
    pred, hist = sample(p, key, x)
    delta = (pred - y) * (2 / 3)
    novelty = 0.0
    for i, (aug, w, eps, s) in reversed(list(enumerate(hist))):
        weight = (1 + 0.5 * eps**2) * j.exp(-2 * s)
        novelty += 0.5 * (((aug**2) @ weight) * (delta**2)).sum(-1)
        if i > 0:
            delta = (delta @ w[:-1].T) * (aug[..., :-1] > 0)
    return novelty


def normalize(raw):
    # Trailing median per episode / vehicle, excluding the step being scored.
    t = j.arange(len(raw))
    times = t[:, None] - j.arange(1, 41)
    before = j.where(times[..., None, None] >= 0, raw[j.maximum(times, 0)], j.inf)
    ordered = j.sort(before, axis=1)
    count = j.minimum(t, 40)
    med = (ordered[t, count // 2] + ordered[t, j.maximum((count - 1) // 2, 0)]) * 0.5
    return j.minimum(raw / j.maximum(med, 1.0e-5), 5.0).at[0].set(j.minimum(1.0, raw[0]))
