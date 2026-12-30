"""Reproduce the selected Edics policy using the task's own simulator."""

from pathlib import Path

import jax
import jax.numpy as j

from .ec3 import policy, world
from .train import load

BRANCH = "jax-edics"
TITLE = "Edics"
SUBTITLE = "两种视野下的分散采集"
ALGORITHM = "Local approach · Dual-scale CNN-MADDPG"
SEED = 7302
MAP_SEED = 64001
DEFAULT = Path("experiments/edics/improved")
PREVIOUS = Path("experiments/edics/full")
CAPACITY = 500
COLORS = ("#6043b5", "#00796e", "#f4f1fa")
STEPS = world.HORIZON


def actor(folder, cfg):
    initial = policy.make_actor(cfg["seed"], cfg["cnn"])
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
            link_range=cfg["link_range"],
            local=cfg.get("local", 0),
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
    from .ec3.vision import image

    fields = {"distance": history.distance}
    for label, spacing in (("fine", 0.5), ("wide", 1.0)):
        patch = jax.vmap(lambda s, scale=spacing: image(s, points, scale))(history)
        # Physical data channel from both input scales, per vehicle.
        fields[label] = patch.reshape(len(history.t), 2, 81, 3)[..., 0]
    stations = []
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
