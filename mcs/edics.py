"""Matched Edics ablations with independent convolutional policy networks."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".10")

from .ec3.__main__ import train
from .ec3.learn import Train
from .ec3.report import evaluate

VARIANTS = {"full": {}, "uniform": {"alpha": 0.}, "single": {"nstep": 1}, "vector": {"cnn": 0}}


def settings(variant, rounds=200):
    config = {"rounds": rounds, "batches": 48, "batch_size": 128, "history": 2, "cnn": 1}
    return Train(**{**config, **VARIANTS[variant]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--run", type=Path, default=Path("runs/edics"))
    parser.add_argument("--out", type=Path, default=Path("runs/edics-check"))
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--variant", choices=VARIANTS.keys(), default="full")
    args = parser.parse_args()
    if args.command == "train":
        train(settings(args.variant, args.rounds), args.run / args.variant)
    else:
        evaluate(args.run / "full", args.out, variants=VARIANTS)


if __name__ == "__main__":
    main()
