"""Reproduce the selected e-Divert policy using the task's own simulator."""

from pathlib import Path

import jax
import jax.numpy as j

from .divert import policy, world
from .train import load

BRANCH = "jax-e-divert"
TITLE = "e-Divert"
SUBTITLE = "五座充电站的库存分配"
ALGORITHM = "Service-aware CNN-LSTM MADDPG"
SEED = 7303
MAP_SEED = 64002
DEFAULT = Path("experiments/divert/improved")
PREVIOUS = Path("experiments/divert/full")
CAPACITY = 50
COLORS = ("#983859", "#006a8d", "#fbf2f1")
STEPS = policy.HORIZON


def actor(folder, cfg):
    initial = policy.make_actor(cfg["seed"])
    return load(folder / "best.npz", initial)


def run(model, cfg, points, method, record=False):
    key = jax.random.key(SEED)

    def trial(p, k):
        return policy.episode(
            p,
            model,
            k,
            method=method,
            tape=record,
            memory=cfg["memory"],
            demand=cfg.get("demand", False),
        )

    outputs, data = jax.jit(jax.vmap(trial))(points, jax.random.split(key, len(points)))
    if record:
        data = jax.tree.map(lambda a: j.swapaxes(a, 0, 1), data)
    return outputs, data


LEARNED = "maddpg"
HEURISTIC = "edge"


def capture(folder, cfg):
    points = j.asarray(world.scene(MAP_SEED, True))
    scores, tape = run(actor(folder, cfg), cfg, points[None], LEARNED, record=True)
    states = tape
    history = jax.tree.map(
        lambda x, y: j.concatenate((x[None], y[:, 0])), world.reset(), states
    )
    metrics = jax.vmap(world.metrics, (0, None))(history, points)
    ratio = history.remaining / 5.0
    fields = {
        "stock": history.stock,
        "charged": history.charged,
        "distance": history.distance,
    }
    stations = world.STATIONS
    return (
        history,
        points[:, :3],
        ratio,
        metrics,
        fields,
        world.OBSTACLES,
        stations,
        world.RADIUS,
        scores,
    )
