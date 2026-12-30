"""Check checkpoint identities, selection, decision budgets and raw paired results."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import convoy
from .fleet import summarize
from .train import digest, load


def verify_training(run, cfg):
    """The folder, optimizer, observation version and training domains must agree."""
    from .learn import Train
    from .mixed import DOMAINS
    from .world import Config

    size, kind, seed = run.parts
    shared = size == "shared"
    mappo = kind == "mappo"
    expected = Train(
        algo="mappo" if mappo else "mabptt",
        seed=int(seed),
        every=200,
        batch=96 if shared else 128,
        updates=12000 if shared else 10000,
        validation=128 if shared else 256,
        team_pg=0.0 if mappo else 8.0,
    )
    worlds = [Config(**w) for w in (cfg["world"], *cfg.get("additional", []))]
    if shared:
        base = convoy.scenarios()["4d4c-relay"]
        required = [
            replace(base, drones=d, cars=c, road_map=m, staging="coverage", battery=capacity)
            for d, c, m, capacity in DOMAINS
        ]
    else:
        dispatch = "nearest" if kind in ("pg8", "mappo") else kind
        required = [convoy.scenarios()[f"{size}-{dispatch}"]]
    if Train(**cfg["train"]) != expected or worlds != required:
        raise ValueError(f"Mislabeled training run {run}")


def verify_reachability(folder, info):
    from .deployment import bound
    from .episode import paired_keys
    from .world import Config, World

    recorded = json.loads((folder / "reach.json").read_text())
    world = World(Config(**info["world"]))
    recomputed = bound(world, paired_keys(info["seed"], info["count"]))
    if (
        recomputed != recorded
        or max(m["response"] for m in info["methods"].values()) > recomputed["reachable"] + 1e-5
    ):
        raise ValueError(f"Reachability check failed for {folder}")


def verify(root):
    hashes = set()
    total = 0
    models = sorted(root.glob("*/*/*/best.npz")) + sorted(root.glob("long/*/*/*/best.npz"))
    for model in models:
        folder = model.parent
        timing = json.loads((folder / "timing.json").read_text())
        cfg = json.loads((folder / "config.json").read_text())
        if folder.is_relative_to(root / "road-sf"):
            from .learn import Train
            from .world import Config

            method = folder.parent.name
            pg = method == "pg8"
            expected = Train(
                algo="mabptt" if pg else "mappo",
                seed=73,
                batch=64,
                updates=2000,
                every=100,
                validation=128,
                team_pg=8.0 if pg else 0.0,
            )
            if (
                Config(**cfg["world"]) != Config(city="sf", road=True, drones=4, cars=4)
                or Train(**cfg["train"]) != expected
                or cfg["init_actor_sha256"] != digest(root / "sf" / method / "31/best.npz")
            ):
                raise ValueError(f"Invalid street transfer in {folder}")
        if folder.is_relative_to(root / "long"):
            verify_training(folder.relative_to(root / "long"), cfg)
            if timing["sha256"] in hashes:
                raise ValueError(f"Duplicated long-run weights in {folder}")
        steps = cfg["world"]["horizon"] * cfg["train"]["batch"] * cfg["train"]["updates"]
        if timing["sha256"] != digest(model) or steps != timing["team_steps"]:
            raise ValueError(model)
        layers = load(model, peers=cfg["world"].get("peers", False))
        if not all(np.isfinite(v).all() for layer in layers for v in layer):
            raise ValueError(model)
        with (folder / "validation.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        top = max(rows, key=lambda r: float(r["score"]))
        if "additional" in cfg:
            for row in rows:
                domains = [float(row[f"domain{i}_score"]) for i in range(1 + len(cfg["additional"]))]
                np.testing.assert_allclose(float(row["score"]), np.mean(domains))
        with np.load(model, allow_pickle=False) as data:
            if int(data["step"]) != int(top["step"]) or int(rows[-1]["team_steps"]) != steps:
                raise ValueError(model)
            np.testing.assert_allclose(data["score"], float(top["score"]), rtol=1e-6)
        hashes.add(timing["sha256"])
        total += steps
    referenced = set()
    reports = sorted(root.glob("report/*/summary.json"))
    for path in reports:
        info = json.loads(path.read_text())
        is_convoy = path.parent.name.startswith("convoy-")
        if is_convoy:
            cfg = convoy.scenarios()[path.parent.name.removeprefix("convoy-")]
            specs = (spec.split("=", 1) for spec in convoy.policies(cfg, root))
            expected = {label: digest(model) for label, model in specs}
            if expected != {label: x["sha256"] for label, x in info["methods"].items()}:
                raise ValueError(f"Wrong checkpoint for method in {path}")
            if info["count"] != 512 or info["seed"] != convoy.SEED:
                raise ValueError(f"Unexpected evaluation split in {path}")
        if is_convoy or path.with_name("reach.json").exists():
            verify_reachability(path.parent, info)
        with path.with_name("episodes.csv").open() as stream:
            raw = list(csv.DictReader(stream))
        if len(raw) != len(info["methods"]) * info["count"]:
            raise ValueError(f"Unexpected trial count in {path}")
        if is_convoy:

            def column(key, rows=raw):
                return np.asarray([float(r[key]) for r in rows])

            expected = (
                -column("weighted_aoi")
                - 0.3 * column("delay")
                + 8 * column("response")
                - 0.002 * column("energy")
            )
            np.testing.assert_allclose(column("score"), expected, rtol=0, atol=2e-5)
        for name, metrics in info["methods"].items():
            if metrics["sha256"]:
                referenced.add(metrics["sha256"])
            rows = [r for r in raw if r["method"] == name]
            if [int(r["index"]) for r in rows] != list(range(info["count"])):
                raise ValueError(path)
            for field in rows[0].keys() - {"method", "index"}:
                np.testing.assert_allclose(metrics[field], np.mean([float(r[field]) for r in rows]))
            if "recharged" in metrics:
                cfg = info["world"]
                initial = cfg["battery"] * (cfg["drones"] + cfg["cars"]) / 1000
                used = [float(r["energy"]) - float(r["recharged"]) for r in rows]
                balances = [initial * (1 - float(r["remaining"])) for r in rows]
                np.testing.assert_allclose(used, balances, atol=0.015)
    if (root / "long").exists():
        summary = json.loads((root / "report" / "convoy.json").read_text())
        calculated = convoy.summarize(root / "report")
        if (
            summary["seed"] != calculated["seed"]
            or summary["count"] != calculated["count"]
            or len(summary["contrasts"]) != len(calculated["contrasts"])
            or summary["means"] != calculated["means"]
        ):
            raise ValueError("Invalid convoy statistics")
        for a, b in zip(summary["contrasts"], calculated["contrasts"], strict=True):
            for field in ("from", "to"):
                if a[field] != b[field]:
                    raise ValueError("Invalid convoy pair")
            for field in ("mean_delta", "paired_scenario_ci95"):
                for metric in convoy.METRICS:
                    np.testing.assert_allclose(a[field][metric], b[field][metric], atol=1e-9)
    fleet = root / "report" / "fleet"
    if fleet.exists():
        recorded = json.loads((fleet / "comparison.json").read_text())
        calculated = summarize(fleet / "episodes.csv")
        for field, result in calculated.items():
            for statistic, value in result.items():
                np.testing.assert_allclose(recorded[field][statistic], value, atol=1e-9)
    if referenced != hashes or not models or not reports:
        raise ValueError("Report / actor mismatch")
    print(f"Verified {len(models)} selected actors, {total:,} team steps and {len(reports)} paired reports.")


def verify_moves(trace, cfg):
    """Reconstruct legal car positions from published actions, without rerunning JAX."""
    from .data import load_scene

    scene = load_scene(cfg.city, road_map=cfg.road_map)
    positions = scene.nodes.tolist()
    steps = 0
    for method in trace["methods"]:
        name = method["name"]
        if method["checkpoint"] and digest(method["checkpoint"]) != method["sha256"]:
            raise ValueError(f"Wrong model for {name}")
        initial = trace["frames"][0][name]["xy_m"][cfg.drones :]
        nodes = [[i for i, xy in enumerate(positions) if xy == pt] for pt in initial]
        if not all(nodes) or len(nodes) != cfg.cars:
            raise ValueError(f"Invalid road start for {name}")
        for row in trace["frames"][1:]:
            cars = row[name]["xy_m"][cfg.drones :]
            actions = row[name]["action"][cfg.drones :]
            for i, (pt, act) in enumerate(zip(cars, actions, strict=True)):
                if act not in range(9):
                    raise ValueError(f"Bad action at step {row['t']}")
                allowed = scene.neighbors[nodes[i], act]
                nodes[i] = [j for j in allowed if positions[j] == pt]
                if not nodes[i]:
                    raise ValueError(f"{name} car {i} left the road at step {row['t']}")
                steps += 1
            if len(cars) != cfg.cars:
                raise ValueError(f"Missing car at step {row['t']}")
    return steps


def verify_replays():
    from . import atlas
    from .recording import check_distinct, check_preview, inspect
    from .world import Config

    entries = []
    moves = 0
    for size in (None, "6d3c", "8d8c", "sf"):
        media = Path("showcase") / (size or "")
        trace = json.loads((media / "trace.json").read_text())
        info = json.loads((media / "recording.json").read_text())
        if size == "sf":
            cfg = Config(city="sf", drones=4, cars=4, road=True)
            checkpoint = "release/road-sf/pg8/73/best.npz"
        elif size is None:
            cfg = replace(convoy.scenarios()["160kj-reserve"], staging="coverage", road_map=2)
            checkpoint = "release/long/4d4c/relay/73/best.npz"
        else:
            cfg = convoy.scenarios()[f"{size}-nearest"]
            checkpoint = f"release/long/{size}/pg8/73/best.npz"
        if (
            Config(**trace["world"]) != cfg
            or trace["checkpoint"] != checkpoint
            or info["ticks"] != [f["t"] for f in trace["frames"]]
            or info["ticks"] != list(range(cfg.horizon + 1))
            or info["unique_screens"] != cfg.horizon + 1
            or atlas.data_uri(cfg.city) not in (media / "replay.html").read_text()
        ):
            raise ValueError(f"Fleet recording mismatch: {media}")
        moves += verify_moves(trace, cfg)
        item = inspect(Path("."), "jax", variant=size)
        entries.append(dict(item, branch=size or "4d4c"))
    media = Path("release/report/fleet")
    archive = json.loads((media / "recording.json").read_text())
    check_preview(media, archive)
    for field, file in (
        ("summary", "summary.json"),
        ("html", "replay.html"),
        ("poster", "poster.jpg"),
        ("video", "replay.mp4"),
    ):
        if digest(media / file) != archive[field + "_sha256"]:
            raise ValueError(f"Changed fleet report {file}")
    report = json.loads((media / "summary.json").read_text())
    for name in ("MAPPO-31", "PG8-31"):
        if report["methods"][name]["sha256"] != archive["checkpoints"][name]:
            raise ValueError(f"Wrong model in historical fleet replay: {name}")
    check_distinct(entries)
    print(
        f"Verified the archived fleet replay and four distinct fleet recordings with 121 frames each and {moves:,} car actions."
    )


if __name__ == "__main__":
    verify(Path("release"))
    verify_replays()
