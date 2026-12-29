"""Train and replay the social-aware vehicular incentive game."""

import argparse
import os
from pathlib import Path

from .game import Game, Scenario, relationship
from .ppo import Training


def main():
    # Keep the local GPU available to other tests. JAX allocates on demand.
    os.environ.setdefault("XLA_CLIENT_MEM_FRACTION", "0.10")
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "graph"):
        p = cmds.add_parser(name)
        p.add_argument("--users", type=int, default=10)
        p.add_argument("--rounds", type=int, default=64)
        p.add_argument("--graph", choices=["published", "er", "none"], default="published")
        p.add_argument("--mu", type=float, default=0.9)
        p.add_argument("--graph-seed", type=int, default=7)
        if name == "train":
            for field, default in vars(Training()).items():
                p.add_argument("--" + field.replace("_", "-"), default=default, type=type(default))
            p.add_argument("--out", required=True, type=Path)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--until", type=int)
    p = cmds.add_parser("eval")
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=350471)
    p.add_argument("--count", type=int, default=1024)
    p.add_argument("--compare", nargs="*", default=[], help="label=additional_run_directory")
    args = parser.parse_args()
    if args.command == "eval":
        from .report import report

        report(args.run, args.out, args.seed, args.count, args.compare)
        return
    scenario = Scenario(**{key: vars(args)[key] for key in vars(Scenario())})
    if args.command == "graph":
        print(relationship(scenario))
    else:
        from .train import train

        cfg = Training(**{key: vars(args)[key] for key in vars(Training())})
        train(Game(scenario), cfg, args.out, args.resume, args.until)


if __name__ == "__main__":
    main()
