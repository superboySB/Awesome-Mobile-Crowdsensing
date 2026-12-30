"""Run paired fleet, closure and battery ablations with fixed weights and seeds."""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

from . import deployment, episode, report, train
from .world import Config, World

SEED = 891203
SEEDS = (31, 73, 211)
METRICS = ("response", "delay", "aoi", "energy", "recharged", "charging", "depleted", "alive", "score")


def scenarios():
    """A paired control and treatment see the same targets, requests and radio capacity."""
    base = Config(
        drones=4, cars=4, road=True, staging="connected", pd=True, charging=True, radio="scheduled"
    )
    cases = {}
    for d, c in [(4, 4), (6, 3), (8, 8), (5, 2)]:
        for mode in ("nearest", "relay"):
            cases[f"{d}d{c}c-{mode}"] = replace(base, drones=d, cars=c, dispatch=mode)
        cases[f"{d}d{c}c-peers"] = replace(base, drones=d, cars=c, dispatch="relay", peers=True)
    for m in (1, 2, 3):
        cases[f"closure{m}-prior"] = replace(base, road_map=m)
        cases[f"closure{m}-routed"] = replace(base, road_map=m, dispatch="relay")
        cases[f"closure{m}-coverage"] = replace(base, road_map=m, dispatch="relay", staging="coverage")
    for capacity in (160, 220):
        for safety in (False, True):
            label = "reserve" if safety else "plain"
            cases[f"{capacity}kj-{label}"] = replace(
                base, battery=capacity * 1000.0, dispatch="relay", reserve=safety
            )
    # Positions outside the training traces, and a compound transfer case.
    for layout in (421, 422, 423):
        cases[f"static-{layout}"] = replace(base, mode="random", data_seed=layout, dispatch="relay")
    cases["surge"] = replace(
        base, drones=5, cars=2, road_map=3, staging="coverage", dispatch="relay", interval=20
    )
    # Keep 7 agents, hence 6 calls per batch, and test every other mixed split.
    for cars in (1, 3, 4, 5, 6):
        cases[f"surge-{7 - cars}d{cars}c"] = replace(cases["surge"], drones=7 - cars, cars=cars)
    return cases


def policies(cfg, root):
    if cfg.peers:
        return [f"Peers={root}/long/4d4c/peers/73/best.npz"]
    current = f"{cfg.drones}d{cfg.cars}c"
    # Any policy can execute on a different team size. Never change weights at test time.
    specs = ["Field=release/field/pg8/31/best.npz", f"Long={root}/long/4d4c/pg8/73/best.npz"]
    if current in ("6d3c", "8d8c"):
        specs.append(f"Native={root}/long/{current}/pg8/73/best.npz")
    if current == "6d3c":
        specs.append(f"MAPPO={root}/long/6d3c/mappo/73/best.npz")
        if cfg.dispatch == "relay":
            specs.append(f"NativeRelay={root}/long/6d3c/relay/73/best.npz")
    if cfg.dispatch == "relay":
        for name, group in (("Relay", "4d4c"), ("Mixed", "shared")):
            specs.extend(f"{name}-{seed}={root}/long/{group}/relay/{seed}/best.npz" for seed in SEEDS)
    return specs


def run(cfg, root, out, count):
    w = World(cfg)
    results = report.paired(w, policies(cfg, root), out, SEED, count)
    reach = deployment.bound(w, episode.paired_keys(SEED, count))
    train.write_json(out / "reach.json", reach)
    if max(m["response"] for m in results.values()) > reach["reachable"] + 1e-5:
        raise ValueError(f"Response above geometric upper bound for {out}")
    jax.clear_caches()


def rows(path):
    with (path / "episodes.csv").open() as handle:
        records = list(csv.DictReader(handle))
    groups = {}
    summary = json.loads((path / "summary.json").read_text())
    for name in summary["methods"]:
        data = [r for r in records if r["method"] == name]
        if [int(row["index"]) for row in data] != list(range(summary["count"])):
            raise ValueError(f"Wrong number or order of trials for {name}")
        mat = np.array([[float(r[field]) for field in METRICS] for r in data])
        if not np.isfinite(mat).all():
            raise ValueError(path)
        group = name.split("-")[0]
        groups.setdefault(group, {})[name] = mat
    for name in ("Mixed", "Relay"):
        if name in groups and set(groups[name]) != {f"{name}-{s}" for s in SEEDS}:
            raise ValueError(f"Missing seeds for {name}")
    result = {group: np.mean(list(items.values()), axis=0) for group, items in groups.items()}
    if "Relay" in groups:
        result["Relay73"] = groups["Relay"]["Relay-73"]
    return result


def comparisons():
    # Always use the same published weights on both sides of an isolated control change.
    for d, c in [(4, 4), (6, 3), (8, 8), (5, 2)]:
        a = f"{d}d{c}c-nearest"
        b = f"{d}d{c}c-relay"
        yield a, "Field", b, "Field"
        yield b, "Field", b, "Relay"
        yield a, "Field", b, "Relay"
        yield b, "Relay", b, "Mixed"
        yield b, "Relay73", f"{d}d{c}c-peers", "Peers"
        if (d, c) == (6, 3):
            yield a, "Native", b, "NativeRelay"
            yield b, "Native", b, "NativeRelay"
            yield b, "Relay73", b, "NativeRelay"
    for m in (1, 2, 3):
        a, b, c = (f"closure{m}-{s}" for s in ("prior", "routed", "coverage"))
        yield a, "Field", b, "Field"
        yield b, "Relay", c, "Relay"
        yield a, "Field", c, "Relay"
        yield c, "Relay", c, "Mixed"
    for cap in (160, 220):
        for algo in ("Field", "Relay", "Mixed"):
            yield f"{cap}kj-plain", algo, f"{cap}kj-reserve", algo
    for case in ("static-421", "static-422", "static-423", "surge"):
        yield case, "Field", case, "Relay"
        yield case, "Relay", case, "Mixed"
    for case in scenarios():
        if case.startswith("surge-"):
            yield "surge", "Relay", case, "Relay"


def summarize(root):
    data = {}
    count = None
    means = {}
    for name, config in scenarios().items():
        path = root / f"convoy-{name}"
        info = json.loads((path / "summary.json").read_text())
        if Config(**info["world"]) != config or info["seed"] != SEED:
            raise ValueError(f"Mismatched benchmark for {path}")
        count = count or info["count"]
        if info["count"] != count:
            raise ValueError(f"Unpaired trials at {path}")
        data[name] = rows(path)
        means[name] = {k: dict(zip(METRICS, v.mean(0).tolist())) for k, v in data[name].items()}
    # Each row keeps the scenario paired across methods and seeds.
    rng = np.random.default_rng(2081)
    weights = rng.multinomial(count, np.full(count, 1 / count), size=10000) / count
    contrasts = []
    for src, ref, dest, method in comparisons():
        delta = data[dest][method] - data[src][ref]
        bounds = np.quantile(weights @ delta, [0.025, 0.975], axis=0)
        contrasts.append(
            {
                "from": [src, ref],
                "to": [dest, method],
                "mean_delta": dict(zip(METRICS, delta.mean(0).tolist())),
                "paired_scenario_ci95": dict(zip(METRICS, bounds.T.tolist())),
            }
        )
    return {"seed": SEED, "count": count, "means": means, "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("release"))
    parser.add_argument("--out", type=Path, default=Path("runs/report"))
    parser.add_argument("--case", choices=(*scenarios(), "all", "summary"), default="all")
    parser.add_argument("--count", type=int, default=512)
    args = parser.parse_args()
    for name, config in scenarios().items():
        if args.case in ("all", name):
            print(name)
            run(config, args.root, args.out / f"convoy-{name}", args.count)
    if args.case in ("all", "summary"):
        from .convoy_report import chart, result_table

        stats = summarize(args.out)
        train.write_json(args.out / "convoy.json", stats)
        result_table(args.out, stats, METRICS)
        chart(args.out, stats)


if __name__ == "__main__":
    main()
