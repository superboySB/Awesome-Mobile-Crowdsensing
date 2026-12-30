"""Train or evaluate two UAVs using a shared PPO policy and convolutional memory."""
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

from mcs.train import digest, save, write_json

from .learn import Train, build, rollout
from .world import HORIZON, scene


def train(cfg, path):
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / "config.json", asdict(cfg))
    state, update = build(cfg)
    bank = j.asarray(np.stack([scene(i, True) for i in range(10000, 10256)]))
    fixed = j.asarray(scene())
    validation = j.asarray(np.stack([scene(i, True) for i in range(20000, 20064)]))

    @jax.jit
    def validate(net, points):
        scores, _ = rollout(net, points, jax.random.key(cfg.seed), cfg.recurrent, reserve=cfg.reserve)
        return jax.tree.map(j.mean, scores)

    start = perf_counter()
    best = -np.inf
    losses = np.zeros(4)
    print(jax.devices()[0].device_kind, flush=True)
    with (path / "validation.csv").open("w") as stream:
        for t in range(cfg.rounds + 1):
            if t:
                ka, kb = jax.random.split(jax.random.fold_in(jax.random.key(cfg.seed), t))
                index = jax.random.randint(ka, (cfg.worlds,), 0, len(bank))
                state, losses = update(state, bank[index].at[0].set(fixed), kb)
            if t % cfg.every and t != cfg.rounds:
                continue
            row = {k: float(v) for k, v in validate(state[0], validation).items()}
            row["score"] = row["efficiency"] + row["collection"] + .25 * row["alive"]
            row.update(round=t, transitions=t * HORIZON * cfg.worlds, policy=float(losses[0]),
                       critic=float(losses[1]), imitation=float(losses[2]), entropy=float(losses[3]),
                       seconds=perf_counter() - start)
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(row)
            if t == 0:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if row["score"] > best:
                best = row["score"]
                save(path / "best.npz", state[0], step=t, score=best)
            print(f"{t:04d} | efficiency {row['efficiency']:.4f} | data {row['collection']:.2%} | "
                  f"alive {row['alive']:.1%} | fair {row['fairness']:.3f} | "
                  f"BC {row['imitation']:.4f} | {row['seconds']:.1f} s", flush=True)
    write_json(path / "run.json", {"device": jax.devices()[0].device_kind, "jax": jax.__version__,
                                   "seconds": perf_counter() - start, "sha256": digest(path / "best.npz")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--run", type=Path, default=Path("runs/jppo"))
    parser.add_argument("--out", type=Path, default=Path("runs/jppo-eval"))
    parser.add_argument("--variant", choices=("full", "reset"), default="full")
    parser.add_argument("--rounds", type=int, default=2500)
    parser.add_argument("--imitation", type=float, default=2.)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reserve", action="store_true", help="Use route-aware charging reserves")
    group.add_argument("--approach", action="store_true", help="Use reserves and fly to a safe sensing radius")
    args = parser.parse_args()
    if args.command == "train":
        cfg = Train(rounds=args.rounds, imitation=args.imitation, recurrent=args.variant == "full",
                    reserve=2 if args.approach else int(args.reserve))
        train(cfg, args.run / args.variant)
    else:
        from .report import evaluate
        evaluate(args.run, args.out)


if __name__ == "__main__":
    main()
