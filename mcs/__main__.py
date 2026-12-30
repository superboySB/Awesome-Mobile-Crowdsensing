"""Docker entry point for training, paired evaluation and replay."""

import argparse
from dataclasses import fields
from pathlib import Path

from .learn import Train
from .world import Config, World


def options(parser, cls):
    choices = {
        "city": ("kaist", "sf"),
        "mode": ("mobile", "fixed", "random", "static", "arrival"),
        "algo": ("mappo", "ippo", "mabptt", "a2c"),
        "radio": ("range", "sinr", "scheduled"),
        "staging": ("central", "area", "connected", "coverage"),
        "dispatch": ("nearest", "relay"),
    }
    for field in fields(cls):
        flag = "--" + field.name.replace("_", "-")
        if field.type is bool:
            parser.add_argument(flag, action="store_true")
        else:
            parser.add_argument(
                flag, default=field.default, type=field.type, choices=choices.get(field.name)
            )


def config(args, cls):
    return cls(**{f.name: getattr(args, f.name) for f in fields(cls)})


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    subs = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("train", "Fit and select a checkpoint"),
        ("eval", "Paired test scenes with optional offline replay"),
        ("inspect", "Check inputs and list scene dimensions"),
    ):
        p = subs.add_parser(name, help=help_text)
        options(p, Config)
        if name != "inspect":
            p.add_argument("--out", required=True, type=Path)
        if name == "train":
            options(p, Train)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--init-actor", type=Path, help="warm-start the actor with a fresh optimizer")
            p.add_argument("--until", type=int, help="stop at an update without changing the LR schedule")
        if name == "eval":
            p.add_argument(
                "--policies",
                nargs="+",
                default=["greedy", "random"],
                help="greedy, hold, random, or Name=path/to/best.npz",
            )
            p.add_argument("--count", type=int, default=256)
            p.add_argument("--seed", type=int, default=350471)
            p.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    world = World(config(args, Config))
    if args.command == "train":
        from .train import train

        train(world, config(args, Train), args.out, args.resume, args.until, args.init_actor)
    elif args.command == "eval":
        from .report import paired

        paired(world, args.policies, args.out, args.seed, args.count, args.replay)
    else:
        import jax

        print(world.c, jax.devices())
        print(
            f"{world.n} targets, {world.e} emergencies, {len(world.map.nodes)} road nodes, "
            f"{len(world.map.edges)} transitions, {len(world.map.zones)} no-fly zones"
        )


if __name__ == "__main__":
    main()
