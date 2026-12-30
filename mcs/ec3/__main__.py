"""Train and evaluate a two-UAV MADDPG controller inside mcs-docker."""
import argparse
import csv
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".10")

import jax
import jax.numpy as j
import numpy as np

from mcs.episode import paired_keys
from mcs.train import digest, save, write_json

from .learn import Train, build
from .policy import episode
from .world import HORIZON, scene


def scenes(start, count):
    return j.asarray(np.stack([scene(start + i, 1.) for i in range(count)]))


def train(cfg, path):
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / "config.json", asdict(cfg))
    state, update = build(cfg)
    # Keep replay batches diverse, including the upstream map once per round.
    bank = scenes(10000, 256)
    fixed = j.asarray(scene())
    validation = scenes(20000, 64)

    @jax.jit
    def validate(net):
        def run(points, key):
            return episode(points, net, key, link_range=cfg.link_range, visibility=cfg.visibility)[0]
        values = jax.vmap(run)(validation, paired_keys(cfg.seed, len(validation)))
        return jax.tree.map(j.mean, values)

    start = perf_counter()
    best = -np.inf
    losses = np.zeros(2)
    print(jax.devices()[0].device_kind, flush=True)
    with (path / "validation.csv").open("w") as stream:
        for step in range(cfg.rounds + 1):
            if step:
                key = jax.random.fold_in(jax.random.key(cfg.seed), step)
                index = jax.random.randint(key, (cfg.worlds,), 0, len(bank))
                batch = bank[index].at[0].set(fixed)
                state, losses = update(state, batch, j.array(step - 1))
            if step % cfg.every and step != cfg.rounds:
                continue
            row = {k: float(v) for k, v in validate(state.actor).items()}
            row["score"] = row["efficiency"] + .65 * row["collection"] - .0005 * row["collisions"] + cfg.link_weight * row["link"]
            row.update(round=step, transitions=step * HORIZON * cfg.worlds, critic_loss=float(losses[0]),
                       actor_loss=float(losses[1]), seconds=perf_counter() - start)
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(row)
            if step == 0:
                writer = csv.DictWriter(stream, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if row["score"] > best:
                best = row["score"]
                save(path / "best.npz", state.actor, step=step, score=best)
            print(f"{step:03d} | efficiency {row['efficiency']:.4f} | data {row['collection']:.2%} | "
                  f"collisions {row['collisions']:.1f} | reward {row['reward']:.1f} | "
                  f"link {row['link']:.1%} | critic loss {row['critic_loss']:.4f} | {row['seconds']:.1f} s")
    write_json(path / "run.json", {"device": jax.devices()[0].device_kind, "jax": jax.__version__,
                                  "seconds": perf_counter() - start, "sha256": digest(path / "best.npz")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--run", type=Path, default=Path("runs/ec3"))
    parser.add_argument("--out", type=Path, default=Path("runs/ec3-eval"))
    parser.add_argument("--plain", type=Path, help="Optional run trained with imitation weight 0")
    for key, value in asdict(Train()).items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = vars(parser.parse_args())
    command = args.pop("command")
    plain = args.pop("plain")
    path, out = args.pop("run"), args.pop("out")
    if command == "train":
        train(Train(**args), path)
    else:
        from .report import evaluate
        evaluate(path, out, plain)


if __name__ == "__main__":
    main()
