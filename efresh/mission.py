"""Finite data harvesting with a shared 2.4 GHz base station and sequential contention."""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from mcs.world import crosses, distance

MAP = np.loadtxt(Path(__file__).with_name("poi.csv"), delimiter=",")
POS = j.asarray(MAP[:, :2] * 1000)
BITS = j.asarray(MAP[:, 2] * 30)
BS = j.array([500.0, 500.0])
WALLS = (
    j.array(
        [
            (0, 4, 1, 5),
            (4, 6, 5, 7),
            (4, 12, 5, 13),
            (5, 13, 6, 14),
            (6, 5, 7, 6),
            (10, 3, 11, 4),
            (10, 13, 11, 15),
            (12, 0, 13, 1),
            (15, 11, 16, 12),
        ]
    )
    * 62.5
)
BUDGET = 400000.0
H = 500


class State(NamedTuple):
    pos: jax.Array
    bits: jax.Array
    initial: jax.Array
    energy: jax.Array
    feedback: jax.Array


def reset(key, n=2, jitter=True):
    scale = jax.random.uniform(key, BITS.shape, minval=0.85, maxval=1.15) if jitter else j.ones_like(BITS)
    scale = scale * BITS
    return State(j.tile(BS, (n, 1)), scale, scale, j.full(n, BUDGET), j.zeros((n, 4)))


def channel(d):
    loss = 20 * j.log10(4 * j.pi * d / 0.125 + 0.001)
    snr = 26 - loss - 30 + 90
    return snr, j.log2(1 + 10 ** (snr / 10))


def fairness(state):
    fraction = 1 - state.bits / state.initial
    norm = (fraction**2).sum()
    return j.where(norm < 1e-4, 0.0, fraction.sum() ** 2 / (len(fraction) * j.maximum(norm, 1e-8)))


def quality(state):
    delivery = 1 - state.bits.sum() / state.initial.sum()
    used = 1 - state.energy.mean() / BUDGET
    fair = fairness(state)
    return j.stack((delivery, fair, used, delivery * fair / j.maximum(used, 1e-6)))


def capacity_time(demand, speed, rate, available):
    """Tighten the backhaul reservation as small packets finish.

    A tangent of sum(min(bits, speed*time)) upper bounds demand, so every
    iterate is feasible, including a truncated iteration on a dense cluster.
    """
    peak = demand.max() / speed

    def refine(t):
        open_ = demand > speed * t
        fixed = j.where(open_, 0.0, demand).sum()
        bound = (available * rate - fixed) / (rate + speed * open_.sum())
        return j.clip(bound, t, peak)

    return refine(refine(refine(0.0)))


def transfer(bits, pos, move, duration, greedy, reserve=False):
    snr, rate = channel(distance(pos - BS))
    mask = (bits > 0.001) & (distance(pos - POS) <= 60.0)
    count = mask.sum()
    speed = 0.4 / (count + 0.001)
    max_time = j.where(mask, bits, 0.0).max() / speed
    available = 60.0 - move
    if reserve:
        limit = capacity_time(j.where(mask, bits, 0.0), speed, rate, available)
        # In this mode the model requests a fraction of feasible time.
        duration = limit if greedy else limit * j.clip(duration / 60.0, 0, 1)
    elif greedy:
        duration = j.minimum(max_time, available / (1 + speed * count / rate))
    collect = j.minimum(available, j.clip(duration, 0, 60))
    exploit = j.where(mask, j.minimum(bits, speed * collect), 0)
    tx = exploit.sum() / rate
    ratio = j.where(tx > 0, j.minimum(1.0, (available - collect) / j.maximum(tx, 1e-8)), 1.0)
    sent = exploit * ratio
    work = j.minimum(max_time / (collect + 0.001), 1.0)
    usage = j.minimum(1.0, available / j.maximum(1e-8, tx + collect))
    penalty = (1 - ratio) + ((count == 0) & (collect > 0))
    return sent, collect, tx * ratio, work * usage, penalty, snr, ratio


def step(s, action, greedy=False, reserve=False, detailed=False):
    """Action is dx,dy in map cells and collection fraction. Each row belongs to one UAV."""
    delta = j.clip(action[:, :2], -16, 16) * 62.5
    length = distance(delta)
    limit = j.minimum(1000.0, s.energy * 20.001 / 10)
    delta = delta * j.minimum(1.0, limit / length)[:, None]
    attempt = s.pos + delta
    blocked = ((attempt < 0) | (attempt >= 993.75)).any(-1) | crosses(s.pos, attempt, WALLS)
    pos = j.where(blocked[:, None], s.pos, attempt)
    move = j.where((delta == 0).all(-1), 0.0, distance(delta) / 20.001)

    def service(data, item):
        p, travel, duration, power, wall = item
        active = power > 10 * travel
        sent, collect, tx, eff, penalty, snr, ratio = transfer(data, p, travel, duration, greedy, reserve)
        sent = j.where(active, sent, 0.0)
        left = data - sent
        used = j.minimum(power, travel * 10 + collect * 5 + tx * 0.398)
        good = eff * sent.sum() / (0.01 * j.maximum(used, 1e-6))
        cost = wall + penalty + j.where(sent.sum() > 0, 0.0, left.sum() / s.initial.sum())
        feedback = j.stack((travel / 60.0, (travel + collect + tx) / 60.0, snr / 50.0, ratio))
        split = j.stack((travel, collect, tx)) if detailed else None
        return left, (used, j.where(active, good, 0.0), j.where(active, cost, 0.0), feedback, sent, split)

    bits, (used, gain, penalty, feedback, sent, split) = jax.lax.scan(
        service, s.bits, (pos, move, action[:, 2] * 60, s.energy, blocked)
    )
    after = State(pos, bits, s.initial, s.energy - used, feedback)
    reward = fairness(after) * gain.mean() - penalty.mean()
    result = (sent, feedback[:, 1] * 60, used, blocked)
    return after, reward, (*result, split) if detailed else result


def trim_leg(s, shift):
    """Remove only a suffix of a checked flight, preserving its live sensor set.

    Starting at the proposed endpoint, solve the quadratic intersection
    with each covered sensor's 60 m disk along the reverse flight ray.
    Leave 0.5 m slack at the most restrictive exit.
    """
    length = distance(shift)
    direction = shift / length[:, None]
    r = (s.pos + shift)[:, None] - POS
    radius2 = j.square(r).sum(-1)
    inside = (radius2 <= 60**2) & (s.bits > 0.001)
    along = (r * direction[:, None]).sum(-1)
    exit_distance = along + j.sqrt(j.maximum(0.0, along**2 + 60**2 - radius2))
    room = j.where(inside, exit_distance, j.inf).min(-1)
    remove = j.where(inside.any(-1), j.clip(room - 0.5, 0.0, length), 0.0)
    return shift * (1 - remove / length)[:, None]


def guide(s, guard=False):
    """Feasible target controller with a return waypoint when an obstacle blocks line of sight."""
    positions = j.clip(POS, 2.0, 992.0) if guard else POS
    rel = positions[None] - s.pos[:, None]
    d = distance(rel)
    blocked = crosses(s.pos[:, None], positions[None], WALLS)
    width = s.pos.shape[0]
    # Assign disjoint sectors first, then let any free team member finish.
    owner = j.floor(POS[:, 0] * width / 1000).astype(int)
    viable = (s.bits > 0.001) & ~blocked
    own = owner == j.arange(width)[:, None]
    priority = d - 35 * j.log1p(s.bits) - 250 * own
    pick = j.where(viable, priority, j.inf).argmin(-1)
    selected = positions[pick]
    waypoint = j.where(viable.any(-1, keepdims=True), selected, BS)
    if guard:
        # A two-leg detour to the closest remaining group whenever direct
        # sight is blocked. Check both segments before committing a waypoint.
        fallback = positions[j.where(s.bits > 0.001, priority, j.inf).argmin(-1)]
        line = j.linspace(60.0, 936.0, 8)
        via = j.stack(j.meshgrid(line, line), -1).reshape(-1, 2)
        bad = crosses(s.pos[:, None], via[None], WALLS) | crosses(via[None], fallback[:, None], WALLS)
        cost = distance(s.pos[:, None] - via) + distance(fallback[:, None] - via)
        detour = via[j.where(bad, j.inf, cost).argmin(-1)]
        waypoint = j.where(viable.any(-1, keepdims=True), selected, detour)
    done = (s.bits <= 0.001).all()
    target = j.where(done, s.pos, waypoint)
    _, rate = channel(distance(target - BS))
    travel = distance(target - s.pos) / 20.001
    available = j.maximum(0.0, 60 - travel)
    mask = (distance(target[:, None] - POS) <= 60) & (s.bits > 0.001)
    peak = j.where(mask, s.bits, 0.0).max(-1)
    count = mask.sum(-1)
    bound = j.minimum(peak * (count + 0.001) / 0.4, available / (1 + 0.4 / rate))
    obs = j.column_stack(
        (
            (target - s.pos) / 500,
            travel / 50,
            rate / 10,
            bound / 60,
            peak / 30,
            count / 10,
            s.energy / BUDGET,
            s.feedback,
            j.broadcast_to(quality(s)[:2], (width, 2)),
        )
    )
    return target, bound, obs
