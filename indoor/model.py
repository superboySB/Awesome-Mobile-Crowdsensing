"""Separate vehicle policies with destination features and a centralized value baseline."""

import jax
import jax.numpy as j
import numpy as np

from .env import A, K, P

CHANNELS = 18


def init(seed):
    rng = np.random.default_rng(seed)

    def linear(n, m, scale=1.0):
        return j.asarray(rng.normal(scale=scale / n**0.5, size=(A, n, m)), j.float32), j.zeros((A, m))

    return {
        "local": linear(411, 32),
        "policy": linear(32, K, 0.01),
        "action": linear(CHANNELS, 16),
        "gate": linear(32, 16, 0.10),
        "score": linear(16, 1, 0.15),
        "critic": linear(32 + A * 8, 48),
        "value": linear(48, 1, 0.20),
    }


def dense(p, x):
    w, b = p
    if x.ndim == 3:
        return j.einsum("bai,aio->bao", x, w) + b
    return j.einsum("baki,aio->bako", x, w) + b[:, None]


def features(w, s):
    raw = w.observe(s)
    seen = raw[:, : w.n]
    node = s.node
    dest = w.dest[node]
    here = w.nodes[node]
    after = w.nodes[dest]
    service = w.service[node]
    allowed = w.valid[node]
    gather = lambda values, ids: jax.vmap(lambda a, i: j.append(a, 0.0)[i])(values, ids)
    current = gather(seen, service)
    future = gather(seen, w.hood[dest])
    # Three vehicles initially favor F3 and two F4. A preferred target is
    # an input, never a hard route or command. Only the current floor has
    # demand observations, the other floor has its public static positions.
    home = (j.arange(A) >= 3).astype(j.int32)
    other = here[:, 0] != home
    outstanding = seen > 0
    choices = j.where(other[:, None], w.poi[None, :, 0] == home[:, None], outstanding)
    # Keep the teams spatially separated when starting on the same floor.
    group = j.array([0, 1, 2, 0, 1])
    bands = j.where(home == 0, 3, 2)
    region = j.clip(((w.poi[None, :, 2] - 120) * bands[:, None]) // 600, 0, bands[:, None] - 1)
    d = w.dist[node]
    priority = d + 4 * (region != group[:, None]) - 0.005 * seen
    target = j.argmin(j.where(choices, priority, 1.0e5), axis=-1)
    direction = d[j.arange(A), target, None] - w.dist[dest, target[:, None]]
    direction = j.where(choices.any(1)[:, None], j.clip(direction, -2, 1), 0.0)
    movement = (after - here[:, None]).astype(j.float32)
    elevator = j.abs(movement[..., 0])
    reverse = (dest == s.prev[:, None]) & (node[:, None] != s.prev[:, None])
    peers = after[:, :, None] - here[None, None]
    near = (peers[..., 0] == 0) & (j.abs(peers[..., 1:]).max(-1) <= 20)
    crowd = (near * (~j.eye(A, dtype=bool)[:, None])).sum(-1)
    features = j.stack(
        [
            j.minimum(current.sum(-1) / 100, 1.75),
            (current > 0).sum(-1) / 2.0,
            (current > 0).any(-1),
            j.minimum(future.sum(-1) / 250.0, 2.0),
            (future > 0).sum(-1) / 4.0,
            direction,
            direction == 1,
            elevator,
            elevator * other[:, None],
            crowd / 3.0,
            reverse,
            dest == node[:, None],
            j.minimum(1.0, j.abs(movement[..., 1]) / 30.0),
            j.minimum(1.0, j.abs(movement[..., 2]) / 30.0),
            j.clip(movement[..., 1] / 20.0, -1.0, 1.0),
            j.clip(movement[..., 2] / 20.0, -1.0, 1.0),
            (after[..., 0] == home[:, None]),
            (dest == w.dest[node, 27, None]) & w.valid[node, 27, None],
        ],
        -1,
    )
    # Normalize all 411 components. A nonempty distant target is encoded as
    # 0.1, the same input magnitude as ten visible fingerprint units.
    obs = j.concatenate(
        [
            j.where(seen == 1, 0.1, seen / 100.0),
            raw[:, w.n : w.n + 5],
            raw[:, w.n + 5 : -1] / j.tile(j.array([1.0, 1000.0, 1000.0]), A),
            raw[:, -1:] / 250.0,
        ],
        -1,
    )
    tab = j.stack(
        [
            here[:, 0],
            here[:, 1] / 1000.0,
            here[:, 2] / 1000.0,
            outstanding.mean(1),
            current.sum((1, 2)) / 1000.0,
            (s.t % P) / P + j.zeros(A),
            s.t / 250.0 + j.zeros(A),
            j.mean(s.visits[s.t // P] > 0) + j.zeros(A),
        ],
        -1,
    )
    return obs, features, allowed, tab.ravel()


def forward(p, x, prior=0.0):
    obs, f, mask, global_state = x
    h = j.tanh(dense(p["local"], obs))
    action = j.tanh(dense(p["action"], f))
    gate = dense(p["gate"], h)
    logits = (
        dense(p["policy"], h) + dense(p["score"], action)[..., 0] + (action * gate[:, :, None]).sum(-1)
    )
    aux = j.broadcast_to(global_state[:, None], (*h.shape[:2], A * 8))
    c = j.tanh(dense(p["critic"], j.concatenate((h, aux), -1)))
    v = dense(p["value"], c)[..., 0]
    if prior:
        logits = logits + prior * controller(None, x, "patrol")
    return j.where(mask, logits, -1.0e9), v


def controller(p, x, method, prior=0.0):
    if method in ("trained", "argmax"):
        return forward(p, x, prior)[0]
    _, f, mask, _ = x
    if method == "random":
        score = j.zeros_like(f[..., 0])
    elif method == "greedy":
        score = 6 * f[..., 0] + 2 * f[..., 3] - 0.1 * f[..., 9] - 0.3 * f[..., 10]
    elif method == "patrol":
        score = (
            5 * f[..., 0]
            + 2 * f[..., 1]
            + f[..., 3]
            + 1.7 * f[..., 5]
            + 1.5 * f[..., 6]
            + f[..., 8]
            - 0.2 * f[..., 9]
            - 0.5 * f[..., 10]
        )
    else:
        raise KeyError(method)
    return j.where(mask, score, -1.0e9)
