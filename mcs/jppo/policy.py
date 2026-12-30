"""Joint categorical and Gaussian policy with a convolutional external memory."""
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np
from scipy.sparse.csgraph import shortest_path

from mcs.policy import network

from .world import BASE, CAPACITY, EPS, HORIZON, RADIUS, WALL, decode, legal

SLOTS = 4
CHANNELS = 4
MEMORY = (4, 4, SLOTS, CHANNELS)
VECTOR = 16


def _paths():
    coords = np.indices((16, 16)).reshape(2, -1).T
    graph = np.abs(coords[:, None] - coords).sum(-1) == 1
    graph &= ~WALL.ravel()[:, None] & ~WALL.ravel()
    distance, predecessor = shortest_path(graph, directed=False, return_predecessors=True)
    nxt = coords[predecessor.T.clip(min=0)] + .5
    return distance.astype(np.float32), nxt.astype(np.float32)


PATH, NEXT = _paths()


def observe(s, points, reserve=False):
    """Give both possible tasks a legal next waypoint without looking ahead."""
    xy = j.minimum(points[:, :2], 15.89)
    cell = j.array([16, 1])
    src = s.pos.astype(j.int32) @ cell
    d = j.linalg.norm(points[:, :2] - s.pos[:, None], axis=-1)
    arrived = d <= RADIUS
    near = j.linalg.norm(s.pos - BASE, axis=-1)
    # The fixed scene contains one site whose fifth never exceeds the sensing threshold.
    viable = (j.minimum(1., s.remaining) * points[:, 2] / 5) > EPS
    jobs = ((xy[:, 0] >= 8)[None] == j.arange(2)[:, None]) & viable
    path = j.asarray(PATH)[src]
    hops = path[:, xy.astype(j.int32) @ cell]
    # An arrival radius, rather than proximity to the target cell centre,
    # determines whether the next action can already collect data.
    estimate = d + .2 * hops if reserve == 2 else hops + d * .25
    priority = j.where(arrived, d, 2 + estimate)
    target = j.where(jobs, priority, j.inf).argmin(1)
    row = j.arange(2)
    goals = j.stack((xy[target], j.broadcast_to(BASE, (2, 2))), axis=1)
    dst = goals.astype(j.int32) @ cell
    length = path[row[:, None], dst]
    waypoint = j.asarray(NEXT)[src[:, None], dst]
    delta = j.where((length <= 1)[..., None], goals, waypoint) - s.pos[:, None]
    if reserve == 2:
        # Test both the shortcut and the first full-throttle endpoint.
        # A diagonal near a corner can slip through the sampled segment.
        direct = goals - s.pos[:, None]
        gap = j.linalg.norm(direct, axis=-1, keepdims=True)
        direct_step = direct
        probe = s.pos[:, None, None] + direct_step[:, :, None] * j.linspace(0., 1., 17)[None, None, :, None]
        first = direct_step / j.maximum(gap, 1.)
        clear = (gap[..., 0] < 5.) & legal(probe).all(-1) & legal(s.pos[:, None] + first)
        delta = j.where(clear[..., None], direct_step, delta)
    delta /= j.maximum(j.linalg.norm(delta, axis=-1, keepdims=True), 1.)
    active = (s.energy >= EPS)
    served = arrived[row, target]
    # A flight back to the pad costs 0.1 per unit. Keep five units in
    # reserve, plus three times the nominal route cost for course corrections.
    limit = j.minimum(20., 5. + .3 * length[:, 1]) if reserve else 20.
    fields = (
        active, jobs.any(-1), served, near <= RADIUS, s.energy / CAPACITY, s.energy < limit,
        s.energy < CAPACITY - .01, s.pos[:, 0] / 16, s.pos[:, 1] / 16, near / 16,
        j.minimum(1., d[row, target] / 3.), s.remaining[target] / 5, jobs.mean(1),
        (arrived & (s.remaining > 0)).sum(1) / 5., s.charge_mode, j.full(2, s.t / HORIZON),
    )
    return j.stack(fields, -1).astype(j.float32), delta


def raster(s, points):
    """Global 8x8 channels for walls, job volume, visits, craft and power."""
    idx = (points[:, :2] / 2).astype(j.int32) @ j.array([8, 1])
    volumes = j.bincount(idx, weights=points[:, 2] * s.remaining / 10, length=64)
    visits = j.bincount(idx, weights=s.visits / 20, length=64)
    obs = j.asarray(WALL).reshape(8, 2, 8, 2).mean((1, 3))
    xy = (s.pos / 2).astype(j.int32)
    craft = j.zeros((8, 8, 2)).at[xy[:, 0], xy[:, 1], j.arange(2)].set(s.energy / CAPACITY)
    base = j.zeros((8, 8)).at[2, 6].set(1.)
    planes = j.stack((obs, volumes.reshape(8, 8), j.log1p(visits.reshape(8, 8)), base), -1)
    return j.concatenate((planes, craft), -1)


def rule(vector):
    """A low-energy threshold rule used as one baseline and auxiliary supervision."""
    active = vector[..., 0] > 0
    jobs = vector[..., 1] > 0
    arrived = vector[..., 2] > 0
    parked = vector[..., 3] > 0
    mode = ~jobs | (vector[..., 5] > 0) | (parked & (vector[..., 6] > 0) & (vector[..., 14] > 0))
    stop = j.where(mode, parked, arrived)
    forward = j.where(stop | ~active, -1., 1.)
    command = j.stack((forward, j.zeros_like(forward)), -1)
    return mode.astype(j.int32) @ j.array([1, 2]), command


def movement(s, axes, category, command):
    mode = decode(category)
    direct = axes[j.arange(2), mode.astype(j.int32)]
    across = j.stack((-direct[:, 1], direct[:, 0]), -1)
    throttle = .5 * (j.clip(1.45 * command[:, :1], -1., 1.) + 1)
    straight = throttle * direct
    delta = straight + throttle * .4 * j.clip(command[:, 1:], -1., 1.) * across
    delta = delta / j.maximum(j.linalg.norm(delta, axis=-1, keepdims=True), 1.)
    fallback = j.where(legal(s.pos + straight)[:, None], straight, 0.)
    return mode, j.where(legal(s.pos + delta)[:, None], delta, fallback)


class Prediction(NamedTuple):
    logits: j.ndarray
    mean: j.ndarray
    std: j.ndarray
    value: j.ndarray


def make_actor(seed):
    keys = iter(jax.random.split(jax.random.key(seed), 9))
    init = jax.nn.initializers.glorot_uniform()

    def kernel(i, o, size=1):
        return init(next(keys), (size, size, i, o))

    merged = SLOTS * CHANNELS
    return {
        "image": kernel(6, 8, 3), "read": kernel(merged, CHANNELS, 3),
        "query": kernel(8 + CHANNELS, CHANNELS), "write": kernel(8 + 2 * CHANNELS, merged),
        "input": kernel(merged, merged * 3), "hidden": kernel(merged, merged * 3),
        "out": kernel(8 + 2 * CHANNELS, 4),
        "head": network(next(keys), (64 + VECTOR * 2, 64, 64, 9)),
        "log_std": j.full((2, 2), -1.2),
    }


def conv(x, kernel, stride=1):
    if kernel.shape[0] == 1:
        return x @ kernel[0, 0]
    return jax.lax.conv_general_dilated(x, kernel, (stride, stride), "SAME",
                                        dimension_numbers=("NHWC", "HWIO", "NHWC"))


def cell(net, image, memory, explain=False):
    """Read all memory slots, attend with the current frame and gate writes."""
    features = jax.nn.relu(conv(image, net["image"], 2))
    merged = memory.reshape((*memory.shape[:-2], -1))
    read = j.tanh(conv(merged, net["read"]))
    query = conv(j.concatenate((features, read), -1), net["query"])
    score = j.einsum("bxyc,bxysc->bs", query, memory)
    context = j.einsum("bs,bxysc->bxyc", jax.nn.softmax(score), memory)
    combined = j.concatenate((features, read, context), -1)
    write = j.tanh(conv(combined, net["write"]))
    ir, iz, candidate = j.split(conv(write, net["input"]), 3, axis=-1)
    hr, hz, hidden = j.split(conv(merged, net["hidden"]), 3, axis=-1)
    reset = jax.nn.sigmoid(ir + hr)
    update = jax.nn.sigmoid(iz + hz)
    nxt = update * merged + (1 - update) * j.tanh(candidate + reset * hidden)
    result = j.tanh(conv(combined, net["out"])), nxt.reshape(memory.shape)
    return (*result, jax.nn.softmax(score)) if explain else result


def predict(net, memory, vector, image, recurrent=True, explain=False):
    if not recurrent:
        memory = j.zeros_like(memory)
    spatial, nxt, *slots = cell(net, image, memory, explain)
    x = j.concatenate((vector.reshape((len(vector), -1)), spatial.reshape((len(vector), -1))), axis=-1)
    for w, b in net["head"][:-1]:
        x = j.tanh(x @ w + b)
    w, b = net["head"][-1]
    x = x @ w + b
    mu = x[..., 4:8].reshape((-1, 2, 2))
    std = j.broadcast_to(j.exp(j.clip(net["log_std"], -2.7, -.35)), mu.shape)
    return (nxt, Prediction(x[..., :4], mu, std, x[..., 8]), *slots)


def likelihood(y, action, movement):
    """Log probability of sampled commands before deterministic actuation."""
    logp = jax.nn.log_softmax(y.logits)
    cat = j.take_along_axis(logp, action[..., None], -1)[..., 0]
    delta = (movement - y.mean) / y.std
    normal = -.5 * (delta**2 + j.log(2 * j.pi)) - j.log(y.std)
    entropy = j.log(y.std) + .5 * j.log(2 * j.pi * j.e)
    return cat + normal.sum((-2, -1)), entropy.sum((-2, -1)) - (j.exp(logp) * logp).sum(-1)
