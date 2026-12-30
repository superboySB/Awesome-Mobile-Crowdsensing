"""Re-run paired policies and export the decisions behind the fleet recordings."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import jax
import numpy as np

from . import episode, replay, train
from .world import Config, World

AGENT = "release/long/4d4c/relay/73/best.npz"
REFERENCE = "release/field/pg8/31/best.npz"


def record(out, checkpoint=AGENT, reference=REFERENCE, seed=513401, *, road_map=2):
    cfg = Config(
        drones=4,
        cars=4,
        road=True,
        road_map=road_map,
        pd=True,
        charging=True,
        battery=160000.0,
        reserve=True,
        staging="coverage",
        dispatch="relay",
        radio="scheduled",
    )
    methods = (
        ("长训 · 协同派单 + 返航", checkpoint, "relay", True),
        ("长训 · 协同派单", checkpoint, "relay", False),
        ("原模型 · 就近派单", reference, "nearest", False),
        ("原模型 · 协同派单", reference, "relay", False),
        ("原模型 · 协同派单 + 返航", reference, "relay", True),
        ("Greedy", None, "nearest", False),
    )
    export(out, cfg, methods, seed, "MA-BPTT + PG8 / relay")


def record_fleet(out, size, seed):
    from .convoy import scenarios

    if size == "sf":
        methods = [
            ("MA-BPTT · 路网专训", "release/road-sf/pg8/73/best.npz", "nearest", False),
            ("MA-BPTT · 市政道路迁移", "release/sf/pg8/31/best.npz", "nearest", False),
            ("MAPPO · 路网专训", "release/road-sf/mappo/73/best.npz", "nearest", False),
            ("MAPPO · 市政道路迁移", "release/sf/mappo/31/best.npz", "nearest", False),
        ]
        cfg = Config(city="sf", drones=4, cars=4, road=True)
        return export(out, cfg, methods, seed, "MA-BPTT + PG8 / SF streets")

    native = f"release/long/{size}/pg8/73/best.npz"
    transfer = "release/long/4d4c/pg8/73/best.npz"
    mappo = "release/long/6d3c/mappo/73/best.npz"
    methods = [("MA-BPTT · 本队形", native, "nearest", False)]
    if size == "6d3c":
        methods.append(("MAPPO · 本队形", mappo, "nearest", False))
    methods.append(("MA-BPTT · 4 机 4 车迁移", transfer, "nearest", False))
    export(out, scenarios()[f"{size}-nearest"], methods, seed, f"MA-BPTT + PG8 / {size}")


def export(out, cfg, methods, seed, algorithm):
    checkpoint = methods[0][1]
    key = episode.paired_keys(seed, 1)[0]
    runs = []
    report = {
        "branch": "jax",
        "algorithm": algorithm,
        "seed": seed,
        "checkpoint": checkpoint,
        "sha256": train.digest(checkpoint),
        "world": asdict(cfg),
        "index": 0,
        "methods": [],
        "frames": [{"t": i} for i in range(cfg.horizon + 1)],
    }
    for label, path, dispatch, reserve in methods:
        world = World(replace(cfg, dispatch=dispatch, reserve=reserve))
        fn = episode.evaluate(world, "learned" if path else "greedy", trace=True)
        stats, tape = jax.device_get(jax.jit(fn)(train.load(path, peers=cfg.peers) if path else None, key))
        run = replay.from_trace(world, label, tape)
        for name, values in run["metrics"].items():
            np.testing.assert_allclose(values[-1], stats[name], rtol=1e-5)
        _, _, (_, actions, _, _) = tape
        report["methods"].append(
            {
                "name": label,
                "dispatch": dispatch,
                "reserve": reserve,
                "checkpoint": path,
                "sha256": train.digest(path) if path else None,
                "metrics": {k: float(v) for k, v in stats.items()},
            }
        )
        for t, row in enumerate(report["frames"]):
            row[label] = {
                "xy_m": run["agents"][t].tolist(),
                "energy_fraction": run["energy"][t].tolist(),
                "action": actions[t - 1].tolist() if t else [],
                "charging": np.flatnonzero(run["charging"][t]).tolist(),
                "links": np.argwhere(run["links"][t]).tolist(),
                "relay": np.argwhere(run["relay"][t]).tolist(),
                "pending": np.flatnonzero(run["emergency"][t]).tolist(),
                "metrics": {k: float(v[t]) for k, v in run["metrics"].items()},
            }
        runs.append(run)
    out.mkdir(parents=True, exist_ok=True)
    replay.render(runs, out / "replay.html")
    (out / "trace.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    print("Wrote", len(report["frames"]), "frames for", len(runs), "methods to", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=AGENT)
    parser.add_argument("--reference", default=REFERENCE)
    parser.add_argument("--road-map", type=int, default=2)
    parser.add_argument("--seed", type=int, default=513401)
    parser.add_argument("--fleet", choices=["6d3c", "8d8c", "sf"])
    parser.add_argument("--out", required=True, type=Path)
    args = vars(parser.parse_args())
    fleet = args.pop("fleet")
    if fleet:
        if (args["checkpoint"], args["reference"], args["road_map"]) != (
            AGENT,
            REFERENCE,
            2,
        ):
            parser.error("--fleet uses fixed maps and policies")
        record_fleet(args["out"], fleet, args["seed"])
    else:
        record(**args)
