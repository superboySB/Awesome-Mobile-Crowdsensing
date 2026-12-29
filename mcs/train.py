"""NPZ checkpoints, restartable finite runs and fixed-validation selection."""

import csv
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from . import episode, learn, policy


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, state, **metadata):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, *jax.tree.leaves(state), **metadata)
    tmp.replace(path)


def load(path, template=None):
    template = policy.actor(0) if template is None else template
    with np.load(path, allow_pickle=False) as data:
        leaves, tree = jax.tree.flatten(template)
        arrays = [j.asarray(data[f"arr_{i}"]) for i in range(len(leaves))]
        if any(x.shape != y.shape or x.dtype != y.dtype for x, y in zip(leaves, arrays)):
            raise ValueError(f"Incompatible checkpoint {path}")
        return jax.tree.unflatten(tree, arrays)


def train(world, cfg, directory, resume=False, until=None, init_actor=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=resume)
    config = {"world": asdict(world.c), "train": asdict(cfg)}
    metadata = directory / "config.json"
    latest = directory / "last.npz"
    history = directory / "validation.csv"
    if until is not None and not 0 < until <= cfg.updates:
        raise ValueError("until must be in the planned training interval")
    state, update = learn.build(world, cfg)
    if init_actor:
        config["init_actor_sha256"] = digest(init_actor)
        state = (load(init_actor), *state[1:])
    validate = episode.validator(world, cfg.validation)
    start, best, training, validation, rows = 0, -np.inf, 0.0, 0.0, []
    if resume:
        stored = json.loads(metadata.read_text())
        stored["train"].setdefault("team_pg", 0.0)
        stored["world"].setdefault("staging", "central")
        if stored != config:
            raise ValueError("Resume requires identical training and task settings")
        state = load(latest, state)
        with np.load(latest, allow_pickle=False) as saved:
            start = int(saved["step"]) + 1
            best, training, validation = map(float, (saved["score"], saved["train_s"], saved["val_s"]))
        if start > (until or cfg.updates):
            print(directory, "already trained to", start - 1)
            return
        with history.open() as stream:
            rows = [r for r in csv.DictReader(stream) if int(r["step"]) < start]
    else:
        write_json(metadata, config)
    key = jax.random.key(cfg.seed + 1024)
    tic = time.perf_counter()
    update.lower(state, key).compile()
    validate.lower(state[0]).compile()
    compiled = time.perf_counter() - tic
    print(directory, "compiled", round(compiled, 2), "s", jax.devices()[0].device_kind)
    writer = EventFileWriter(str(directory / "tensorboard"), flush_secs=10)
    steps = world.c.horizon * cfg.batch
    try:
        for i in range(start, (until or cfg.updates) + 1):
            metrics = {}
            if i:
                tic = time.perf_counter()
                state, stats = update(state, jax.random.fold_in(key, i))
                jax.block_until_ready(stats)
                training += time.perf_counter() - tic
                if i == 1 or i % 10 == 0:
                    metrics.update({"train/" + k: float(v) for k, v in stats.items()})
            if i % cfg.every == 0 or i == cfg.updates:
                tic = time.perf_counter()
                values = {k: float(v) for k, v in validate(state[0]).items()}
                validation += time.perf_counter() - tic
                metrics.update({"val/" + k: v for k, v in values.items()})
                print(
                    f"{i:5} | score {values['score']:.3f} | AoI {values['aoi']:.3f} | "
                    f"response {values['response']:.1%} | delay {values['delay']:.2f} | {training:.1f}s"
                )
                if not np.isfinite(list(metrics.values())).all():
                    raise FloatingPointError(metrics)
                if values["score"] > best:
                    best = values["score"]
                    save(directory / "best.npz", state[0], step=i, score=best)
                rows.append(
                    dict(step=i, team_steps=steps * i, train_s=training, val_s=validation, **values)
                )
                with history.open("w") as stream:
                    csvout = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
                    csvout.writeheader()
                    csvout.writerows(rows)
            if i % cfg.every == 0 or i in (until, cfg.updates):
                save(latest, state, step=i, score=best, train_s=training, val_s=validation)
            if metrics:
                if not np.isfinite(list(metrics.values())).all():
                    raise FloatingPointError(metrics)
                writer.add_event(
                    Event(
                        wall_time=time.time(),
                        step=i,
                        summary=Summary(
                            value=[Summary.Value(tag=k, simple_value=v) for k, v in metrics.items()]
                        ),
                    )
                )
    finally:
        writer.close()
    write_json(
        directory / "timing.json",
        {
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "compile_s": compiled,
            "train_s": training,
            "val_s": validation,
            "team_steps": steps * (until or cfg.updates),
            "sha256": digest(directory / "best.npz"),
        },
    )
