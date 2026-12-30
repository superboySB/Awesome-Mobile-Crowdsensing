import argparse
import csv
import time
from pathlib import Path

import jax
import numpy as np

from mcs import train

from . import ppo

METRICS = ["delivery", "jain", "used", "efficiency", "reward", "latency_s", "collisions", "active_steps"]


def validate(n, seed, worlds, method, guard, reserve=False, trim=False, saturate=False):
    keys = jax.random.split(jax.random.key(seed), worlds)
    return jax.jit(
        lambda p: jax.vmap(
            lambda k: ppo.flight(
                p, k, n, method, guard=guard, reserve=reserve, trim=trim, saturate=saturate
            )[0]
        )(keys)
    )


def fit(args):
    state, learn = ppo.build(
        args.seed, args.uavs, args.worlds, args.updates, args.guard, args.reserve, args.trim, args.saturate
    )
    check = validate(args.uavs, 96123, 32, "learned", args.guard, args.reserve, args.trim, args.saturate)
    best = -np.inf
    started = time.perf_counter()
    with (args.out / "validation.csv").open("w") as stream:
        log = csv.writer(stream, lineterminator="\n")
        log.writerow(["iteration", *METRICS, "loss", "seconds"])
        for i in range(args.updates + 1):
            loss = 0.0
            if i:
                state, _, loss = learn(state, jax.random.fold_in(jax.random.key(101 + args.seed), i))
            if i % 25 == 0 or i == args.updates:
                row = np.asarray(check(state[0])).mean(0)
                seconds = time.perf_counter() - started
                if not np.isfinite([*row, float(loss)]).all():
                    raise FloatingPointError(i)
                score = row[3] + 5 * row[0]
                if score > best:
                    train.save(args.out / "best.npz", state[0], score=score, step=i)
                    best = score
                print(i, row, seconds)
                log.writerow([i, *row, float(loss), seconds])
                stream.flush()
    train.write_json(
        args.out / "config.json",
        {
            "seed": args.seed,
            "uavs": args.uavs,
            "updates": args.updates,
            "worlds": args.worlds,
            "guard": args.guard,
            "reserve": args.reserve,
            "trim": args.trim,
            "saturate": args.saturate,
            "sha256": train.digest(args.out / "best.npz"),
            "frames": args.updates * args.worlds * 500,
            "seconds": seconds,
            "device": jax.devices()[0].device_kind,
        },
    )


def test(args):
    p = train.load(args.checkpoint, ppo.init(0))
    result = {}
    for name in ["learned", "greedy", "random", "initial"]:
        model = ppo.init(args.seed) if name == "initial" else p
        metrics, tape = jax.jit(
            lambda net, method=name: ppo.flight(
                net,
                jax.random.key(5531),
                args.uavs,
                method,
                jitter=False,
                trace=True,
                guard=args.guard,
                reserve=args.reserve,
                trim=args.trim,
                saturate=args.saturate,
            )
        )(model)
        batch = np.asarray(
            validate(args.uavs, 5532, 128, name, args.guard, args.reserve, args.trim, args.saturate)(model)
        )
        result[name] = {
            "original": dict(zip(METRICS, np.asarray(metrics).tolist())),
            "shifted": dict(zip(METRICS, batch.mean(0).tolist())),
        }
        np.savez_compressed(
            args.out / f"{name}.npz",
            pos=tape[0],
            collected=tape[1],
            energy=tape[2],
            collision=tape[3],
            test=batch,
        )
        print(name, result[name])
    train.write_json(args.out / "results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "test"])
    p.add_argument("--updates", type=int, default=1000)
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--uavs", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--guard", action="store_true")
    p.add_argument(
        "--reserve", action="store_true", help="Recompute the feasible collection and upload split per UAV"
    )
    p.add_argument(
        "--trim", action="store_true", help="Shorten the final approach within the active coverage disks"
    )
    p.add_argument(
        "--saturate", action="store_true", help="Use feasible maximum time, learn approach slack"
    )
    args = p.parse_args()
    if args.saturate and not args.trim:
        p.error("--saturate requires --trim")
    if args.trim and not args.reserve:
        p.error("--trim requires --reserve")
    if args.worlds % 4:
        p.error("Use a multiple of four worlds")
    args.out.mkdir(parents=True, exist_ok=False)
    (fit if args.command == "train" else test)(args)
