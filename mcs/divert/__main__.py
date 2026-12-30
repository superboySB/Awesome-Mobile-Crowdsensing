"""Train two e-Divert actors and test their use of the finite station network."""
import argparse
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".10")

from mcs.ec3.__main__ import train
from mcs.ec3.learn import Train

from . import policy
from .world import scene


@dataclass(frozen=True)
class Charging(Train):
    rounds: int = 400
    batches: int = 48
    batch_size: int = 128
    history: int = 2
    memory: int = 1
    demand: int = 0  # 0 fixed, 1 remaining demand, 2 service location and return margin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--run", type=Path, default=Path("runs/divert"))
    parser.add_argument("--out", type=Path, default=Path("runs/divert-eval"))
    parser.add_argument("--rounds", type=int, default=400)
    parser.add_argument("--imitation", type=float, default=2.)
    parser.add_argument("--variant", choices=("full", "repeat"), default="full")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--demand", action="store_true", help="Cap planned refills by estimated remaining work")
    group.add_argument("--access", action="store_true", help="Route to service positions and skip redundant returns")
    args = parser.parse_args()
    if args.command == "train":
        cfg = Charging(rounds=args.rounds, imitation=args.imitation, memory=int(args.variant == "full"),
                       demand=2 if args.access else int(args.demand))
        train(cfg, args.run / args.variant, policy, scene)
    else:
        from .report import evaluate
        evaluate(args.run, args.out)


if __name__ == "__main__":
    main()
