"""Reproduce the selected DRL-MTVCS policy using the task's own simulator."""

from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mtvcs import agent, learn, rollout, world

from .train import load

BRANCH = "jax-drl-mtvcs"
TITLE = "DRL-MTVCS"
SUBTITLE = "第 17 张地图的跨任务调度"
ALGORITHM = "Route residual IMPALA + PopArt"
SEED = 7306
DEFAULT = Path("experiments/mtvcs/cost")
PREVIOUS = Path("experiments/mtvcs/transfer")
CAPACITY = 30
COLORS = ("#005c87", "#b84413", "#edf4f8")
STEPS = world.HORIZON


def capture(folder, cfg):
    train = cfg["training"]
    seed = train["seed"]
    actor = load(folder / "best.npz", agent.init(jax.random.key(seed)))
    tasks = learn.indexed(world.scenarios(routed=True), j.array([16]))
    # Same fixed episode as task 17, trial 0 of the 20 x 16 paired report.
    from .episode import paired_keys

    keys = paired_keys(SEED, 320)[256:257]
    scores, tape = rollout.evaluator("routed", trace=True)(actor, tasks, keys)
    start, rest, commands = tape
    history = jax.tree.map(lambda x, y: j.concatenate((x, y[:, 0])), start, rest)
    task = jax.tree.map(lambda v: v[0], tasks)
    metrics = jax.vmap(world.metrics, (None, 0))(task, history)
    n = int((task.amount > 0).sum())
    sites = j.column_stack((task.xy[:n], task.amount[:n]))
    ratio = history.left[:, :n] / task.amount[None, :n]
    walls = [[int(x), int(y), 1, 1] for x, y in np.argwhere(task.wall)]
    fields = {
        "command": j.concatenate((j.full((1, 2), 12), commands[:, 0])),
        "charged": history.filled,
        "used": history.used,
        "step": history.steps,
    }
    return (
        history,
        sites,
        ratio,
        metrics,
        fields,
        walls,
        task.stations,
        float(task.radius),
        scores,
    )
