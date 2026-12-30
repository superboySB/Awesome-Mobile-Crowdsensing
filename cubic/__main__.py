import argparse

from .env import T, World
from .train import SEQ, train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "eval"])
    p.add_argument("--city", choices=["KAIST", "NCSU"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--updates", type=int, default=5000)
    p.add_argument("--every", type=int, default=50)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--validation", type=int, default=32)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--variation", type=float, default=1.0)
    p.add_argument("--flight-scale", type=float, default=0.55)
    p.add_argument("--preflight-cost", type=float, default=0.0)
    p.add_argument(
        "--entropy-target",
        type=float,
        help="Regularize each Gaussian proposal entropy to this value in nats",
    )
    p.add_argument(
        "--steer-loss",
        type=float,
        default=0.0,
        help="Train with local steering, geometry checks and distillation on corrected proposals",
    )
    p.add_argument("--lr", type=float, default=0.00035)
    p.add_argument("--model")
    p.add_argument(
        "--local-check", action="store_true", help="Also evaluate local deceleration before map checks"
    )
    p.add_argument("--episodes", type=int, default=128)
    args = p.parse_args()
    if (
        min(
            args.batch,
            args.updates,
            args.every,
            args.epochs,
            args.minibatches,
            args.validation,
            args.episodes,
        )
        < 1
        or args.flight_scale <= 0
        or args.variation < 0
        or args.lr <= 0
        or args.preflight_cost < 0
        or args.steer_loss < 0
        or args.batch * T // SEQ % args.minibatches
    ):
        p.error("Use positive sizes and rate. Minibatches must divide the number of five-step sequences.")
    w = World(args.city)
    if args.command == "train":
        train(w, args)
    else:
        if not args.model:
            p.error("eval requires --model")
        from .report import evaluate

        evaluate(w, args)


if __name__ == "__main__":
    main()
