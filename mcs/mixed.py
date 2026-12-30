"""Share one MA-BPTT actor across team sizes, road connectivity and battery budgets."""

import argparse
from pathlib import Path

from .learn import Train
from .train import train
from .world import Config, World

# Map 3, 5+2 and 8+8 teams are never used in this curriculum.
DOMAINS = (
    (4, 4, 0, 359640.0),
    (6, 3, 1, 359640.0),
    (3, 5, 2, 359640.0),
    (4, 4, 0, 220000.0),
)


def curriculum():
    return tuple(
        World(
            Config(
                drones=drones,
                cars=cars,
                road=True,
                road_map=roads,
                radio="scheduled",
                staging="coverage",
                dispatch="relay",
                pd=True,
                charging=True,
                battery=battery,
            )
        )
        for drones, cars, roads, battery in DOMAINS
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=211)
    p.add_argument("--updates", type=int, default=12000)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--every", type=int, default=200)
    p.add_argument("--validation", type=int, default=128)
    p.add_argument("--team-pg", type=float, default=8.0)
    p.add_argument("--until", type=int)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    tasks = curriculum()
    cfg = Train(
        algo="mabptt",
        seed=args.seed,
        updates=args.updates,
        batch=args.batch,
        validation=args.validation,
        every=args.every,
        team_pg=args.team_pg,
    )
    train(tasks[0], cfg, args.out, resume=args.resume, until=args.until, additional=tasks[1:])


if __name__ == "__main__":
    main()
