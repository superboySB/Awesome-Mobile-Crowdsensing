"""Train and evaluate the independent DisasterVC substitute task in Docker."""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("XLA_CLIENT_MEM_FRACTION", "0.13")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")


def main():
    from .learn import Training
    from .scene import Config, Scene

    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="mode", required=True)
    train = cmds.add_parser("train")
    train.add_argument("out", type=Path)
    train.add_argument("--until", type=int)
    train.add_argument("--resume", action="store_true")
    for k, v in {**asdict(Config()), **asdict(Training())}.items():
        train.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    report = cmds.add_parser("report")
    report.add_argument("out", type=Path)
    report.add_argument("models", nargs="+", type=Path)
    report.add_argument("--pairs", type=int, default=128)
    report.add_argument("--seed", type=int, default=345678)
    args = parser.parse_args()
    if args.mode == "train":
        from .train import train

        cfg = Training(**{k: getattr(args, k) for k in asdict(Training())})
        c = Config(**{k: getattr(args, k) for k in asdict(Config())})
        train(Scene(c), cfg, args.out, args.resume, args.until)
    else:
        from .report import run

        run(args.out, args.models, args.pairs, args.seed)


if __name__ == "__main__":
    main()
