"""Reproduce the selected DRL-CEWS policy using the task's own simulator."""

from pathlib import Path

import jax
import jax.numpy as j

from .cews import learn, policy, world
from .train import load

BRANCH = "jax-drl-cews"
TITLE = "DRL-CEWS"
SUBTITLE = "预测误差与新区域探索"
ALGORITHM = "PPO + episodic EMD"
SEED = 7305
MAP_SEED = 62004
DEFAULT = Path("experiments/cews/improved")
PREVIOUS = Path("experiments/cews/emd")
CAPACITY = 40
COLORS = ("#087350", "#983859", "#edf7f0")
STEPS = world.HORIZON


def actor(folder, cfg):
    initial = policy.make_actor(cfg["seed"])
    return load(folder / "best.npz", initial)


def run(model, cfg, points, method, record=False):
    key = jax.random.key(SEED)
    scores, tape = learn.rollout(
        model, points, key, cfg["stock"], method=method, tape=record, explain=record
    )
    return scores, tape


LEARNED = "ppo"
HEURISTIC = "rule"


def capture(folder, cfg):
    points = j.asarray(world.scene(MAP_SEED, True))
    scores, tape = run(actor(folder, cfg), cfg, points[None], LEARNED, record=True)
    states, heading, choices = tape
    history = jax.tree.map(
        lambda x, y: j.concatenate((x[None], y[:, 0])),
        world.reset(stock=cfg["stock"]),
        states,
    )
    metrics = jax.vmap(world.metrics, (0, None))(history, points)
    ratio = history.remaining / 5.0
    predictor = load(folder / "emd.npz", policy.make_emd(cfg["seed"]))
    cell = world.encode(history.pos)
    surprise = policy.curiosity(predictor, cell[:-1], cell[1:], heading[:, 0])
    factor = learn.episodic_novelty(cell[1:, None])[:, 0]
    moving = (cell[:-1] != cell[1:]).mean(-1)
    bonus = j.minimum(cfg["eta"] * surprise, 0.2) * factor * moving
    fields = {
        "heading": j.concatenate((j.full((1, 2), -1), heading[:, 0])),
        "command": j.concatenate((j.zeros(1, int), choices[:, 0])),
        "mode": history.charge_mode,
        "charged": history.charged,
        "stock": history.stock,
        "surprise": j.concatenate((j.zeros(1), surprise)),
        "novelty": j.concatenate((j.zeros(1), bonus)),
    }
    stations = world.BASE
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
