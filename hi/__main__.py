import argparse
import csv
import time
from pathlib import Path

import jax
import numpy as np

from mcs.train import digest, load, save, write_json

from . import maps, ppo, world

NAMES = ["collection", "jain", "loss", "energy", "efficiency", "air_share_of_total"]


def evaluate(m, method, seed, n, relay_mode="legacy"):
    keys = jax.random.split(jax.random.key(seed), n)
    return jax.jit(
        lambda p: jax.vmap(lambda k: ppo.execute(m, p, k, method, relay_mode=relay_mode)[0])(keys)
    )


def fit(a, m):
    start = time.perf_counter()
    s, update = ppo.build(
        m, a.seed, a.worlds, a.updates, not a.no_eoi, not a.no_copo, a.team_gain, a.relay_mode
    )
    check = evaluate(m, "policy", 7331, 32, a.relay_mode)
    best = -np.inf
    with (a.out / "validation.csv").open("w") as stream:
        log = csv.writer(stream, lineterminator="\n")
        log.writerow(
            [
                "step",
                *NAMES,
                "loss_ppo",
                "seconds",
                *[f"{i}_{k}" for i in range(4) for k in ("phi", "theta")],
            ]
        )
        for i in range(a.updates + 1):
            loss = 0.0
            if i:
                s, loss = update(s, jax.random.fold_in(jax.random.key(a.seed + 10), i))
            if i % 25 and i != a.updates:
                continue
            row = np.array(check(s[0])).mean(0)
            elapsed = time.perf_counter() - start
            angles = np.asarray(jax.nn.sigmoid(s[2]) * 90).ravel()
            if not np.isfinite([*row, float(loss), *angles]).all():
                raise ValueError(i)
            if row[4] > best:
                best = row[4]
                save(a.out / "best.npz", s[0], angles=angles, step=i, score=best)
            log.writerow([i, *row, float(loss), elapsed, *angles])
            stream.flush()
            print(i, row.round(4), round(elapsed, 1), flush=True)
    write_json(
        a.out / "config.json",
        {
            "city": a.city,
            "seed": a.seed,
            "worlds": a.worlds,
            "updates": a.updates,
            "actions": a.actions,
            "moving": a.moving,
            "eoi": not a.no_eoi,
            "hcopo": not a.no_copo,
            "team_gain": a.team_gain,
            "relay_mode": a.relay_mode,
            "device": jax.devices()[0].device_kind,
            "seconds": elapsed,
            "team_steps": a.updates * a.worlds * 100,
            "sha256": digest(a.out / "best.npz"),
        },
    )


def test(a, m):
    result = {}
    policies = {"initial": ppo.init(a.seed), "random": ppo.init(a.seed), "greedy": ppo.init(a.seed)}
    for spec in a.policies:
        name, path = spec.split("=", 1)
        if name in policies or not name.replace("-", "").isalnum():
            raise ValueError(name)
        policies[name] = load(Path(path), ppo.init(0))

    def runner(kind):
        return (
            jax.jit(
                lambda p: ppo.execute(
                    m,
                    p,
                    jax.random.key(9832),
                    kind,
                    shifted=False,
                    trace=True,
                    events=True,
                    relay_mode=a.relay_mode,
                )
            ),
            evaluate(m, kind, 9833, 128, a.relay_mode),
        )

    for kind in ("policy", "random", "greedy"):
        original, tester = runner(kind)
        for label, p in policies.items():
            if (label if label in ("random", "greedy") else "policy") != kind:
                continue
            metrics, tape = original(p)
            batch = np.asarray(tester(p))
            result[label] = {
                "original": dict(zip(NAMES, np.asarray(metrics).tolist())),
                "shifted": dict(zip(NAMES, batch.mean(0).tolist())),
            }
            np.savez_compressed(
                a.out / f"{label}.npz",
                pos=tape[0],
                relay=tape[1][0],
                agent=tape[1][1],
                point=tape[1][2],
                amount=tape[1][3],
                load=tape[2],
                sent=tape[3],
                nodes=tape[4],
                test=batch,
            )
            print(label, result[label])
    write_json(a.out / "results.json", result)
    write_json(
        a.out / "map.json",
        {"city": a.city, "moving": a.moving, "actions": a.actions, "relay_mode": a.relay_mode},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "test"])
    parser.add_argument("--city", choices=list(maps.AREA), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-eoi", action="store_true")
    parser.add_argument("--no-copo", action="store_true")
    parser.add_argument("--moving", action="store_true")
    parser.add_argument("--relay-mode", choices=world.RELAY_MODES, default="legacy")
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--actions", type=int, choices=[10, 20], default=20)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument(
        "--team-gain", type=float, default=0.0, help="Weight the difference in projected team efficiency"
    )
    parser.add_argument("--policies", nargs="+", default=[])
    a = parser.parse_args()
    m = maps.read(a.city, a.moving, a.actions)
    a.out.mkdir(parents=True, exist_ok=False)
    (fit if a.command == "train" else test)(a, m)
