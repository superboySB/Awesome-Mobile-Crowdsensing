import argparse

from .env import City
from .learn import train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "eval"])
    p.add_argument("--city", choices=["bj", "sf"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--updates", type=int, default=9600)
    p.add_argument("--every", type=int, default=240)
    p.add_argument("--validation", type=int, default=32)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--jitter", type=float, default=250.0)
    p.add_argument("--lr", type=float, default=0.00022)
    p.add_argument("--intrinsic", type=float, default=0.3)
    p.add_argument(
        "--deadline", action="store_true", help="Use urgency and contention features, decay curiosity"
    )
    p.add_argument("--model")
    p.add_argument("--episodes", type=int, default=128)
    args = p.parse_args()
    if (
        min(args.batch, args.updates, args.every, args.validation) < 1
        or not 0 <= args.jitter <= 1000
        or args.lr <= 0
        or args.intrinsic < 0
    ):
        p.error(
            "Require positive training sizes and learning rate, nonnegative intrinsic weight and 0–1000 m jitter."
        )
    w = City(args.city)
    if args.command == "train":
        train(w, args)
    else:
        from .report import report

        report(w, args)


if __name__ == "__main__":
    main()
