"""Air-ground crowdsourcing on the original clustered points and directed driving network."""

from typing import NamedTuple

import jax
import jax.numpy as j

from mcs.world import distance

STEPS = 100
RELAY_MODES = ("legacy", "shared", "exclusive")
BUDGET = j.array([1.5e6, 1.5e6, 2e6, 2e6])
IDS = j.arange(4)
AXES = j.stack((j.cos(j.arange(8) * j.pi / 4), j.sin(j.arange(8) * j.pi / 4)), axis=-1)


class State(NamedTuple):
    pos: jax.Array
    node: jax.Array
    load: jax.Array
    initial: jax.Array
    cost: jax.Array
    last: jax.Array


def reset(m, key, perturb):
    initial = j.full(m.points.shape[1], 2000.0)
    if perturb:
        initial *= jax.random.uniform(key, initial.shape, minval=0.8, maxval=1.2)
    node = j.full(2, m.center)
    pos = j.concatenate((j.tile(m.bounds / 2, (2, 1)), m.nodes[node]))
    return State(pos, node, initial, initial, j.zeros(4), j.zeros(4))


def consumption(speed):
    a = (speed / 4.03) ** 2 * 0.5
    return 10 * (
        79.8563 * (1 + 3 * (speed / 120) ** 2)
        + 88.6279 / j.sqrt(j.sqrt(1 + a * a) + a)
        + 0.5 * 0.6 * 1.225 * 0.05 * 0.503 * speed**3
    )


def gain(d):
    angle = j.rad2deg(j.arcsin(j.minimum(50 / d, 1.0)))
    return (0.01 + 0.99 / (1 + 9.6 * j.exp(-0.16 * (angle - 9.6)))) / d**2


def capacity(u_source, u_interfere, hop, c_source, noise=1e-12):
    interference = 0.1 * j.maximum(c_source, 1.0) ** -4
    direct = interference / noise
    first = 0.1 * gain(u_source) / (noise + 0.1 * gain(u_interfere))
    second = 3 * gain(hop) / (noise + interference)
    return j.minimum(first, second), direct


def allocation(matrix, relay_mode):
    """Select cars, actual slant ranges and the MHz per subchannel per pair.

    Both added modes budget three 20 MHz subchannels per car. In the
    two-by-two benchmark, either both UAVs share a car or neither does.
    """
    if relay_mode == "exclusive":
        # Enumerate both one-to-one assignments. Equal totals favor (0, 1).
        swap = matrix[0, 1] + matrix[1, 0] < matrix[0, 0] + matrix[1, 1]
        relay = j.where(swap, j.array([1, 0]), j.array([0, 1]))
        return relay, matrix[j.arange(2), relay, None], 20.0
    if relay_mode not in ("legacy", "shared"):
        raise ValueError(f"Unknown relay mode {relay_mode}")
    relay = matrix.argmin(1)
    width = j.where(relay[0] == relay[1], 10.0, 20.0) if relay_mode == "shared" else 20.0
    return relay, matrix.min(1, keepdims=True), width


def transmit(pos, points, load, events=False, relay_mode="legacy"):
    # Index requests in the same order as the legacy nested (UAV, channel, link) loop.
    d = distance(pos[:, None] - points)
    air = j.sqrt(d[:2] ** 2 + 2500)
    matrix = j.sqrt(j.sum((pos[:2, None] - pos[None, 2:]) ** 2, -1) + 2500)
    relay, hop, width = allocation(matrix, relay_mode)
    _, nearest = jax.lax.top_k(-j.where(load > 0, d, j.inf), 3)
    i = nearest[:2]
    k = nearest[relay + 2]
    ix = j.arange(2)[:, None]
    # Upstream noise spectral density is 5e-20 W/Hz. Preserve the original
    # constant for the 20 MHz case, and scale all three links together.
    noise = 1e-12 * (width / 20)
    snrs = capacity(air[ix, i], air[ix, k], hop, d[relay[:, None] + 2, k], noise)
    snr = j.stack(snrs, axis=-1).reshape(-1)
    pid = j.stack((i, k), -1).reshape(-1)
    agent = j.broadcast_to(j.stack((j.arange(2), relay + 2), -1)[:, None, :], (2, 3, 2)).reshape(-1)
    rates = width * j.log2(1 + snr)
    ok = snr >= 1
    # Earlier successful requests reserve their portion before later reads.
    reserve = (j.tril(pid[:, None] == pid[None, :], k=-1) * j.where(ok, rates, 0)[None, :]).sum(-1)
    available = j.maximum(load[pid] - reserve, 0)
    attempt = j.minimum(rates, available)
    success = attempt * ok
    left = j.maximum(load - j.zeros_like(load).at[pid].add(success), 0)

    def sum_agents(values):
        return j.zeros(4).at[agent].add(values.astype(j.float32))

    detail = (relay, agent, pid, success) if events else relay
    return left, sum_agents(success), sum_agents(j.where(ok, attempt, -attempt)), sum_agents(~ok), detail


def step(m, s, t, delta, choice, events=False, relay_mode="legacy"):
    proposed = s.pos[:2] + delta
    pos = j.where(((proposed >= 0) & (proposed <= m.bounds)).all(-1, keepdims=True), proposed, s.pos[:2])
    node = m.dest[s.node, choice]
    dr = j.linalg.norm(pos - s.pos[:2], axis=-1)
    energy = consumption(j.concatenate((dr, m.length[s.node, choice])) / 10)
    pos = j.concatenate((pos, m.nodes[node]))
    left, good, credit, bad, relay = transmit(
        pos, m.points[j.minimum(t + 1, len(m.points) - 1)], s.load, events, relay_mode
    )
    cost = energy / BUDGET
    reward = credit / s.initial.sum() - 0.5 * cost
    return State(pos, node, left, s.initial, s.cost + cost, good), reward, bad, relay


def measures(s, loss, sent):
    amount = 1 - s.load.sum() / s.initial.sum()
    ratio = 1 - s.load / s.initial
    fairness = ratio.sum() ** 2 / (len(ratio) * (ratio**2).sum() + 0.01)
    error = loss / (4 * STEPS * 3 * 2)
    return j.array(
        [
            amount,
            fairness,
            error,
            s.cost.mean(),
            amount * fairness * (1 - error) / s.cost.mean(),
            sent / s.initial.sum(),
        ]
    )


def features(m, s, t):
    r = j.min(m.bounds) * 0.25
    rel = m.points[j.minimum(t, len(m.points) - 1)][None] - s.pos[:, None]
    d = j.sqrt((rel**2).sum(-1) + j.array([2500.0, 2500.0, 0.0, 0.0])[:, None])
    valid = (d <= r) & (s.load > 0)
    # A local, demand-weighted bearing for the continuous residual head.
    sector = (rel / j.maximum(d[..., None], 1)) @ AXES.T
    weight = j.where(valid, s.load[None] / 2000 * j.exp(-2 * d / r), 0)
    field = j.sum(j.maximum(sector, 0) ** 4 * weight[..., None], axis=1)
    aim = rel[IDS, j.where(valid, d - 90 * s.load[None] / 2000, j.inf).argmin(1)]
    sweep = (
        0.5 + 0.38 * j.stack((j.sin(0.07 * t + IDS * j.pi), j.cos(0.07 * t + IDS * j.pi)), 1)
    ) * m.bounds
    aim = j.where(valid.any(1, keepdims=True), aim, sweep - s.pos)
    neighbors = s.pos[None, :] - s.pos[:, None]
    sep = distance(neighbors)
    neighbors = j.where((sep < r)[..., None], neighbors, 0) / r
    same = neighbors[IDS, IDS ^ 1]
    cross = neighbors[IDS, j.where((IDS[:, None] < 2) != (IDS[None, :] < 2), sep, j.inf).argmin(1)]
    base = j.column_stack(
        (
            2 * s.pos / m.bounds - 1,
            1 - s.cost,
            s.last / 500,
            j.full(4, t / STEPS),
            aim / r,
            same,
            cross,
            j.tanh(field),
        )
    )
    # The differentiable scorer uses only road metadata and currently visible demand.
    dest = m.nodes[m.dest[s.node]]
    length = m.length[s.node]
    moves = (dest - s.pos[2:, None]) / r
    toward = distance(aim[2:, None] / r - moves)
    close = distance(moves[:, :, None] - rel[2:, None] / r)
    potential = (j.exp(-6 * close) * valid[2:, None]).sum(-1)
    extra = j.concatenate(
        (
            moves,
            j.stack(
                (
                    j.minimum(length, 1200) / 300,
                    toward,
                    j.tanh(potential),
                    j.minimum(consumption(j.minimum(length, 1200) / 10) / 2000, 15),
                ),
                axis=-1,
            ),
        ),
        axis=-1,
    )
    prior = -1.5 * toward + 1.5 * extra[..., 4] - 0.9 * extra[..., 5]
    prior = j.where(j.isfinite(length), prior, -1e6)
    return base, extra, prior, aim
