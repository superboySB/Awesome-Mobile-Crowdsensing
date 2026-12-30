"""CrazyMCS tasks, action geometry, sequential collection and energy accounting."""

import json
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

DATA = Path(__file__).with_name("tasks.json")
CHECKSUM = "4f2872c9915fc817792353faf010bab0c2106449e476e344ce28afb2efb5cd10"
MAX_ENERGY = 30.0
EPS = 0.003
HORIZON = 400


class Task(NamedTuple):
    xy: jax.Array
    amount: jax.Array
    stations: jax.Array
    wall: jax.Array
    start: jax.Array
    radius: jax.Array
    node: jax.Array
    background: jax.Array
    moves: jax.Array
    route: jax.Array


class State(NamedTuple):
    pos: jax.Array
    left: jax.Array
    visits: jax.Array
    energy: jax.Array
    used: jax.Array
    filled: jax.Array
    walls: jax.Array
    steps: jax.Array


def scenarios(routed=False):
    from .routing import table
    raw = DATA.read_bytes()
    if sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected task data")
    tasks = []
    for item in json.loads(raw).values():
        data = np.array(item["DATA"], np.float32)
        amount = np.zeros(256, np.float32)
        amount[: len(data)] = data[:, 2]
        xy = np.zeros((256, 2), np.float32)
        xy[: len(data)] = data[:, :2] * 16
        stations = np.array(item["STATION"], np.float32) * 16
        wall = np.zeros((16, 16), bool)
        for x, y, w, h in item["OBSTACLE"]:
            wall[x : x + w, y : y + h] = True
        charge = np.zeros((16, 16), np.float32)
        charge[tuple(stations.astype(int).T)] = 1
        background = np.stack([wall, charge], axis=-1)
        start = np.asarray(item["INIT_POSITION"][1:], np.float32)
        moves = np.array(item["DiscreteToContinuous"], np.float32)
        node = (xy.astype(np.int32) * [16, 1]).sum(-1).astype(np.int32)
        route = table(xy, amount, stations, wall, item["RANGE"], moves) if routed else np.empty((0, 0), np.uint16)
        tasks.append(
            Task(xy, amount, stations, wall, start, np.float32(item["RANGE"]), node, background, moves, route)
        )
    return jax.tree.map(lambda *xs: j.asarray(np.stack(xs)), *tasks)


def reset(task):
    zero = j.zeros(2)
    return State(
        j.tile(task.start, (2, 1)),
        task.amount,
        j.zeros_like(task.amount),
        j.full((2,), MAX_ENERGY),
        zero,
        zero,
        zero,
        j.array(0),
    )


def jain(task, x):
    return j.square(x.sum()) / j.maximum((task.amount > 0).sum() * j.square(x).sum(), 1e-12)


def metrics(task, s):
    taken = task.amount - s.left
    fair = jain(task, taken)
    collection = taken.sum() / task.amount.sum()
    use = s.used.sum() / MAX_ENERGY
    return {
        "collection": collection,
        "fair": fair,
        "visit_fair": jain(task, s.visits),
        "energy": use,
        "efficiency": collection * fair / j.maximum(use, 1e-8),
        "charged": s.filled.sum(),
        "walls": s.walls.sum(),
        "steps": s.steps,
    }


def geometry(task, s):
    # Probe all six points checked in data_collection_1.py. A blocked move still consumes energy.
    length = j.linalg.norm(task.moves, axis=-1)
    alive = s.energy > EPS
    distance = j.minimum(length[None], 10 * s.energy[:, None]) * alive[:, None]
    delta = task.moves[None] * (distance / j.maximum(length[None], 1e-7))[..., None]
    samples = (
        s.pos[:, None, None]
        + delta[:, :, None] * j.array([1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4, 1])[None, None, :, None]
    )
    grid = j.floor(samples).astype(j.int32)
    wall = task.wall[grid[..., 0].clip(0, 15), grid[..., 1].clip(0, 15)].any(-1)
    new = s.pos[:, None] + delta
    blocked = wall | ((new < 0) | (new >= 16)).any(-1)
    pos = j.where(blocked[..., None], s.pos[:, None], new)
    near = j.sqrt(j.square(pos[:, :, None] - task.stations).sum(-1).min(-1))
    return pos, distance, blocked, near


def transition(task, s, actions, geo=None):
    if geo is None:
        geo = geometry(task, s)
    pos, distance, blocked, near = (x[j.arange(2), actions] for x in geo)
    alive = s.energy > EPS
    flow = 0.1 * distance
    battery = j.maximum(s.energy - flow, 0.0)
    charging = near <= task.radius
    filled = j.where(charging, j.minimum(MAX_ENERGY - battery, 6.0), 0.0)
    within = (j.square(pos[:, None] - task.xy).sum(-1) <= task.radius**2) & (task.amount > 0)
    collect = within & (~charging & alive)[:, None]
    remaining = s.left
    visits = s.visits
    reward = j.array(0.0)
    taken = []
    for i in range(2):
        visits = visits + collect[i].astype(j.float32)
        demand = collect[i] * j.minimum(remaining, task.amount * 0.2)
        need = demand.sum()
        value = j.minimum(need, battery[i])
        remaining = j.maximum(remaining - demand * (value / j.maximum(need, 1e-10)), 0.0)
        taken.append(value)
        penalty = 0.1 * (blocked[i].astype(j.float32) + (battery[i] < 6).astype(j.float32))
        reward = (
            reward + (value / (flow[i] + value + 1e-4) + filled[i] / 6) * jain(task, visits) - penalty
        )
    used = flow + j.stack(taken)
    energy = j.maximum(s.energy - used + filled, 0.0)
    active = alive.any()
    nxt = State(
        pos, remaining, visits, energy, s.used + used, s.filled + filled, s.walls + blocked, s.steps + 1
    )
    nxt = jax.tree.map(lambda a, b: j.where(active, a, b), nxt, s)
    reward = j.where(active, reward * 10, 0.0)
    return nxt, reward, (nxt.energy <= EPS).all()


def image(task, s):
    residual = j.zeros(256).at[task.node].add(s.left).reshape(16, 16)
    access = j.zeros(256).at[task.node].add(s.visits).reshape(16, 16)
    ix = s.pos.astype(j.int32)
    vehicle = j.zeros((16, 16, 2)).at[ix[:, 0], ix[:, 1], j.arange(2)].set(s.energy / MAX_ENERGY)
    return j.concatenate(
        [task.background, residual[..., None], j.tanh(access[..., None] / 5), vehicle], -1
    )


def options(task, s, geo):
    """Action-conditioned local measurements derived from the same current map."""
    pos, distance, block, near = geo
    d2 = j.square(pos[:, :, None] - task.xy).sum(-1)
    contact = (d2 <= task.radius**2) & (task.amount > 0)
    charging = near <= task.radius
    collect = contact & ~charging[:, :, None]
    gain = (collect * j.minimum(s.left, 0.2 * task.amount)).sum(-1)
    fresh = (collect * (s.visits == 0)).sum(-1)
    density = (s.left * j.exp(-d2 / 6.0)).sum(-1)
    separation = j.linalg.norm(pos - s.pos[::-1, None], axis=-1)
    level = j.broadcast_to(s.energy[:, None] / MAX_ENERGY, near.shape)
    room = 1 - level
    zero = distance == 0
    features = j.stack(
        (
            gain,
            j.minimum(gain, 0.1) * 10,
            fresh * 0.25,
            density * 0.2,
            separation * 0.1,
            j.minimum(separation, 2.0) * 0.5,
            level,
            charging * room,
            near * 0.2,
            charging,
            zero,
            distance,
            room * near * 0.2,
        ),
        -1,
    )
    valid = (~block) & ((s.energy > EPS)[:, None] | (j.arange(25) == 12))
    return features, valid
