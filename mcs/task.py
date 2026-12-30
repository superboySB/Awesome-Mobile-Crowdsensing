"""Reproduce the selected DRL-EC³ policy using the task's own simulator."""

from pathlib import Path

import jax
import jax.numpy as j

from .ec3 import policy, world
from .train import load

BRANCH = "jax-drl-ec3"
TITLE = "DRL-EC³"
SUBTITLE = "两机直视航线与近距连通"
ALGORITHM = "Visibility-guided MADDPG"
SEED = 7301
MAP_SEED = 62000
DEFAULT = Path("experiments/ec3/improved")
PREVIOUS = Path("experiments/ec3/anchored")
CAPACITY = 500
COLORS = ("#006c65", "#c74218", "#edf6f1")
STEPS = world.HORIZON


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
            visibility=cfg.get("visibility", 0),
            link_range=cfg["link_range"],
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
        "connected": j.linalg.norm(history.pos[:, 0] - history.pos[:, 1], axis=-1)
        <= cfg["link_range"],
        "gap": j.linalg.norm(history.pos[:, 0] - history.pos[:, 1], axis=-1),
        "distance": history.distance,
    }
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
