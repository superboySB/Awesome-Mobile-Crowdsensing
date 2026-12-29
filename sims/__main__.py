"""Chronological SIMS interest prediction with real Ciao reviews."""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("XLA_CLIENT_MEM_FRACTION", "0.12")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")


def main():
    from .train import Config

    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="mode", required=True)
    cmds.add_parser("prepare")
    train = cmds.add_parser("train")
    train.add_argument("out", type=Path)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--until", type=int)
    for k, v in asdict(Config()).items():
        train.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    report = cmds.add_parser("report")
    report.add_argument("out", type=Path)
    report.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    if args.mode == "train":
        from .train import run

        run(Config(**{k: getattr(args, k) for k in asdict(Config())}), args.out, args.resume, args.until)
    elif args.mode == "prepare":
        from .data import prepare

        prepare()
    else:
        from .report import run

        run(args.out, args.models)


if __name__ == "__main__":
    main()
