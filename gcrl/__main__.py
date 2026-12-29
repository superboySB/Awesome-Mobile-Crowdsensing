"""Run a campus experiment or paired evaluation entirely in Docker."""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("XLA_CLIENT_MEM_FRACTION", "0.10")

from .data import SITES
from .learn import Training
from .world import Scenario, World


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("campus", choices=SITES)
    fit.add_argument("output", type=Path)
    fit.add_argument("--drones", type=int, choices=[1, 2, 3], default=2)
    fit.add_argument("--mcl", type=int, choices=[115, 117, 119, 121, 123], default=117)
    fit.add_argument("--resume", action="store_true")
    fit.add_argument("--until", type=int)
    for k, v in asdict(Training()).items():
        fit.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    tune = sub.add_parser("tune")
    tune.add_argument("model", type=Path)
    report = sub.add_parser("report")
    report.add_argument("model", type=Path)
    report.add_argument("output", type=Path)
    report.add_argument("--pairs", type=int, default=64)
    report.add_argument("--seed", type=int, default=230815)
    args = parser.parse_args()
    if args.mode == "train":
        from .train import train

        cfg = Training(**{k: getattr(args, k) for k in asdict(Training())})
        train(
            World(Scenario(args.campus, args.drones, args.mcl)), cfg, args.output, args.resume, args.until
        )
    elif args.mode == "tune":
        from .report import tune

        tune(args.model)
    else:
        from .report import report

        report(args.model, args.output, args.pairs, args.seed)


if __name__ == "__main__":
    main()
