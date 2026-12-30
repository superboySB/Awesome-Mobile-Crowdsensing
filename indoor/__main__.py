import argparse

from .env import World
from .train import train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "eval"])
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--every", type=int, default=40)
    p.add_argument("--validation", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--prior", type=float, default=0.55)
    p.add_argument("--lift", type=float, default=0.1)
    p.add_argument("--dual", type=float, default=0.3)
    p.add_argument("--ride-cost", type=float, default=0.0)
    p.add_argument("--coverage", type=float, default=0.0)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--selection-ride", type=float, default=0.0)
    p.add_argument("--vime", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--model")
    p.add_argument("--alternative", help="Optional reference checkpoint for a paired comparison")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=128)
    args = p.parse_args()
    if (
        min(args.batch, args.every, args.updates, args.validation, args.epochs, args.lr) <= 0
        or args.batch % 2
        or min(
            args.prior,
            args.lift,
            args.dual,
            args.vime,
            args.ride_cost,
            args.coverage,
            args.entropy,
            args.selection_ride,
        )
        < 0
    ):
        p.error(
            "Use an even, positive batch size, positive sizes and rate, and nonnegative coefficients."
        )
    w = World()
    if args.command == "train":
        train(w, args)
    else:
        if not args.model or args.episodes < 2:
            p.error("eval requires --model and at least 2 episodes")
        from .report import evaluate

        evaluate(w, args)


if __name__ == "__main__":
    main()
