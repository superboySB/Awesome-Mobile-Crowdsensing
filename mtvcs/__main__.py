"""Train a shared sensing controller or reproduce a paired evaluation."""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("XLA_CLIENT_MEM_FRACTION", "0.12")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")


def main():
    from .learn import Training

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("output", type=Path)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--until", type=int)
    for k, v in asdict(Training()).items():
        train.add_argument("--" + k.replace("_", "-"), default=v, type=type(v))
    report = sub.add_parser("report")
    report.add_argument("output", type=Path)
    report.add_argument("models", nargs="+", type=Path)
    report.add_argument("--pairs", type=int, default=16)
    report.add_argument("--seed", type=int, default=345678)
    report.add_argument("--deploy", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        from .train import run

        cfg = Training(**{k: getattr(args, k) for k in asdict(Training())})
        run(cfg, args.output, args.resume, args.until)
    else:
        from .report import run

        run(args.models, args.output, args.pairs, args.seed, args.deploy)


if __name__ == "__main__":
    main()
