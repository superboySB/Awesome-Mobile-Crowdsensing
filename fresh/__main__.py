"""Fit and replay a recurrent IQN on RealAoI."""

import argparse
import csv
import time
from pathlib import Path

import jax
import numpy as np

from mcs import replay, train

from . import iqn, task


def evaluate(tab, model, seed, worlds, n, method="iqn"):
    keys = jax.random.split(jax.random.key(seed), worlds)
    return jax.jit(
        jax.vmap(lambda k, p: iqn.rollout(tab, p, k, float(method == "random"), n, method)[0], (0, None))
    )(keys, model)


def fit(args, tab):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    state, step = iqn.learner(
        tab, args.seed, args.uavs, args.actors, age_cost=args.age_cost, legacy=args.legacy_update
    )
    keys = jax.random.split(jax.random.key(90213), 32)

    @jax.jit
    def validate(p):
        return jax.vmap(lambda k: iqn.rollout(tab, p, k, 0.0, args.uavs)[0])(keys).mean(0)

    best = np.inf
    started = time.perf_counter()
    with (out / "validation.csv").open("w") as f:
        log = csv.writer(f, lineterminator="\n")
        log.writerow(["iteration", "frames", "validation_aoi", "kJ_per_UAV", "loss", "seconds"])
        for i in range(args.rounds + 1):
            loss = 0.0
            if i:
                key = jax.random.fold_in(jax.random.key(args.seed + 300), i)
                state, (_, loss) = step(state, key)
            if i % 25 == 0 or i == args.rounds:
                val = np.asarray(validate(state[0]))
                if not np.isfinite(val).all() or not np.isfinite(float(loss)):
                    raise FloatingPointError(i)
                if val[0] < best:
                    train.save(out / "best.npz", state[0], step=i, validation=val)
                    best = val[0]
                elapsed = time.perf_counter() - started
                print(i, val, float(loss), elapsed)
                log.writerow([i, i * args.actors * task.H, *val[:2], float(loss), elapsed])
                f.flush()
    train.write_json(
        out / "config.json",
        {
            "seed": args.seed,
            "age_cost": args.age_cost,
            "legacy_update": args.legacy_update,
            "actors": args.actors,
            "rounds": args.rounds,
            "antennas": args.antennas,
            "packet": args.packet,
            "uavs": args.uavs,
            "count": args.count,
            "device": jax.devices()[0].device_kind,
            "sha256": train.digest(out / "best.npz"),
            "seconds": elapsed,
            "frames": i * args.actors * task.H,
        },
    )


def convert(tab, method, tape):
    (pos, age), hits, energy = jax.device_get(tape)
    n = pos.shape[-1]
    agents = np.asarray(tab.xy)[np.vstack((np.full(n, task.CENTER), pos))] * 100
    age = np.vstack((np.ones(age.shape[1]), age))
    zones = np.array(task.WALLS) * 100
    zones[:, 2:] += zones[:, :2]
    cum = np.r_[0.0, energy.sum(-1).cumsum()]
    return {
        "label": method,
        "city": "RealAoI",
        "extent": np.array([1600.0, 1600.0]),
        "bounds": None,
        "nodes": np.empty((0, 2)),
        "edges": np.empty((0, 2), int),
        "zones": zones,
        "stations": np.empty((0, 2)),
        "n_drones": n,
        "dt": 20,
        "agents": agents,
        "poi": np.broadcast_to(np.asarray(tab.nodes) * 100, (*age.shape, 2)),
        "aoi": age,
        "emergency": np.zeros_like(age, bool),
        "visible": np.ones_like(age, bool),
        "links": np.concatenate((np.zeros_like(hits[:1]), hits)),
        "energy": 1 - np.vstack((np.zeros(n), energy.cumsum(0))) / 1300,
        "relay": np.empty((len(age), n, 0), bool),
        "metrics": {
            "aoi": age.mean(-1).cumsum() / np.arange(1, len(age) + 1),
            "violation": (age > 30).mean(-1).cumsum() / np.arange(1, len(age) + 1),
            "response": np.zeros(len(age)),
            "energy": cum,
        },
    }


def test(args, tab):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    net = train.load(args.checkpoint, iqn.init(0))
    data = {}
    videos = []
    for method in ["iqn", "greedy", "random"]:
        summary, tape = jax.jit(
            lambda p, method=method: iqn.rollout(
                tab,
                p,
                jax.random.key(84123),
                float(method == "random"),
                args.uavs,
                method,
                jitter=False,
                trace=True,
            )
        )(net)
        batch = np.asarray(evaluate(tab, net, 84123, 128, args.uavs, method))
        np.savetxt(out / f"{method}.csv", batch, delimiter=",", header="aoi,energy,coverage,collisions")
        data[method] = {"canonical": np.asarray(summary).tolist(), "perturbed": batch.mean(0).tolist()}
        print(method, data[method])
        if args.compare:
            videos.append(convert(tab, method, tape))
    train.write_json(
        out / "summary.json",
        {
            "methods": data,
            "sha256": train.digest(args.checkpoint),
            "antennas": args.antennas,
            "packet": args.packet,
            "uavs": args.uavs,
            "count": args.count,
        },
    )
    if args.compare:
        replay.render(videos, out / "comparison.html")
    if args.replay:
        from . import show

        measured = show.episode(tab, net, args.uavs)
        measured.update(
            branch=show.BRANCH,
            algorithm=show.ALGORITHM
            if Path(show.CHECKPOINT).is_file()
            and train.digest(args.checkpoint) == train.digest(show.CHECKPOINT)
            else "RealAoI · recurrent IQN",
            seed=show.SEED,
            checkpoint=str(args.checkpoint),
            sha256=train.digest(args.checkpoint),
        )
        show.audit(measured)
        for name, body in show.render(measured).items():
            (out / name).write_text(body, encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("fit", "test"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--actors", type=int, default=32)
    p.add_argument("--uavs", type=int, default=2)
    p.add_argument("--antennas", type=int, default=10)
    p.add_argument("--packet", type=float, default=5.0)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--rounds", type=int, default=1500)
    p.add_argument("--age-cost", type=float, default=0.0, help="Training penalty per step of mean AoI")
    p.add_argument(
        "--legacy-update",
        action="store_true",
        help="Replicate the earlier 12-step sampler and unstratified quantiles",
    )
    p.add_argument("--replay", action="store_true")
    p.add_argument(
        "--compare", action="store_true", help="Also write the optional generic comparison viewer"
    )
    args = p.parse_args()
    if min(args.rounds, args.uavs, args.actors) < 1 or (args.command == "test" and not args.checkpoint):
        p.error("Invalid dimensions or missing --checkpoint")
    table = task.build(args.antennas, args.packet, args.count)
    (fit if args.command == "fit" else test)(args, table)
