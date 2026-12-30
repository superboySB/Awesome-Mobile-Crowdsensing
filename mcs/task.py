"""Reproduce the selected jPPO + ConvNTM policy using the task's own simulator."""

from pathlib import Path

import jax
import jax.numpy as j

from .jppo import learn, policy, world
from .train import load

BRANCH = "jax-jppo-convntm"
TITLE = "jPPO + ConvNTM"
SUBTITLE = "联合任务决策与卷积记忆"
ALGORITHM = "Direct approach · jPPO + ConvNTM"
SEED = 7304
MAP_SEED = 64003
DEFAULT = Path("experiments/jppo/improved")
PREVIOUS = Path("experiments/jppo/full")
CAPACITY = 40
COLORS = ("#364abb", "#be4c16", "#eef2fd")
STEPS = world.HORIZON


def actor(folder, cfg):
    initial = policy.make_actor(cfg["seed"])
    return load(folder / "best.npz", initial)


def run(model, cfg, points, method, record=False):
    key = jax.random.key(SEED)
    scores, tape = learn.rollout(
        model,
        points,
        key,
        cfg["recurrent"],
        method=method,
        tape=record,
        explain=record,
        reserve=cfg.get("reserve", False),
    )
    return scores, tape


LEARNED = "jppo"
HEURISTIC = "rule"


def capture(folder, cfg):
    points = j.asarray(world.scene(MAP_SEED, True))
    scores, tape = run(actor(folder, cfg), cfg, points[None], LEARNED, record=True)
    states, weights, choices = tape
    history = jax.tree.map(
        lambda x, y: j.concatenate((x[None], y[:, 0])), world.reset(), states
    )
    metrics = jax.vmap(world.metrics, (0, None))(history, points)
    ratio = history.remaining / 5.0
    fields = {
        "attention": j.concatenate((j.zeros((1, 4)), weights[:, 0])),
        "command": j.concatenate((j.zeros(1, int), choices[:, 0])),
        "mode": history.charge_mode,
        "charged": history.charged,
    }
    stations = [world.BASE]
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
