"""Independent paired comparison of a tuned policy against its earlier checkpoint."""

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import task
from .train import digest, write_json


def paired(results, method, metric):
    delta = results["tuned"][metric] - results[method][metric]
    means = np.random.default_rng(571).choice(delta, size=(10000, len(delta))).mean(-1)
    return {
        "mean": float(delta.mean()),
        "wins": int((delta > 0).sum()),
        "ci95": np.percentile(means, [2.5, 97.5]).tolist(),
    }


def restore(folder):
    config = json.loads((folder / "config.json").read_text())
    proof = digest(folder / "best.npz")
    if proof != json.loads((folder / "run.json").read_text())["sha256"]:
        raise ValueError(folder)
    return task.actor(folder, config), config, proof


def evaluate(
    run, out, previous_path, reference_path, pilot_path, first, recovery=False
):
    net, config, proof = restore(run)
    previous, old_config, old_proof = restore(previous_path)
    alternative, ref_config, ref_proof = restore(reference_path)
    initial = task.policy.make_actor(config["seed"], config["cnn"])
    methods = {
        "random": (initial, config, "random"),
        "rule": (initial, config, task.HEURISTIC),
        "single": (alternative, ref_config, task.LEARNED),
        "previous": (previous, old_config, task.LEARNED),
        "initial": (initial, config, task.LEARNED),
        "tuned": (net, config, task.LEARNED),
    }
    seeds = np.arange(first, first + 128)
    if recovery:
        methods = {k: methods[k] for k in ("rule", "previous", "tuned")}
        methods["guarded"] = (net, config, "guarded")
    points = j.asarray(np.stack([task.world.scene(int(i), True) for i in seeds]))
    scores = {}
    rows = []
    summary = {
        "sha256": proof,
        "previous_sha256": old_proof,
        "single_sha256": ref_proof,
        "seed": task.SEED,
        "means": {},
        "paired": {},
        "count": len(points),
    }
    if pilot_path:
        pilot, pilot_cfg, summary["pilot_sha256"] = restore(pilot_path)
        methods["pilot"] = (pilot, pilot_cfg, task.LEARNED)
    if recovery:
        # Evaluate all observed failures separately from the fresh experiment.
        diagnostics = []
        with (task.DEFAULT.parent / "comparison" / "episodes.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["method"] == "tuned" and float(row["collection"]) < 0.99999:
                    diagnostics.append((int(row["map_seed"]), float(row["collection"])))
        if diagnostics:
            challenge = j.asarray(
                np.stack([task.world.scene(i, True) for i, _ in diagnostics])
            )
            output, _ = task.run(net, config, challenge, "guarded")
            summary["diagnostic"] = [
                {"seed": i, "before": before, "after": float(after)}
                for (i, before), after in zip(
                    diagnostics, output["collection"], strict=True
                )
            ]
    for label, (actor, cfg, method) in methods.items():
        raw, _ = task.run(actor, cfg, points, method)
        values = scores[label] = {
            k: np.asarray(v, float) for k, v in jax.device_get(raw).items()
        }
        summary["means"][label] = {k: float(v.mean()) for k, v in values.items()}
        rows.extend(
            dict(
                method=label, map_seed=int(seed), **{k: v[i] for k, v in values.items()}
            )
            for i, seed in enumerate(seeds)
        )
        print(
            label,
            "efficiency",
            summary["means"][label]["efficiency"],
            "collection",
            summary["means"][label]["collection"],
        )
    for label in methods.keys() - {"tuned"}:
        summary["paired"][label] = {
            k: paired(scores, label, k) for k in sorted(scores[label])
        }
    summary["paired"] = dict(sorted(summary["paired"].items()))
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", summary)
    with (out / "episodes.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=task.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/comparison"))
    parser.add_argument("--previous", type=Path, default=task.PREVIOUS)
    parser.add_argument(
        "--reference", type=Path, default=task.PREVIOUS.parent / "single"
    )
    parser.add_argument("--pilot", type=Path, default=task.PREVIOUS.parent / "pilot")
    parser.add_argument(
        "--pilot-only",
        action="store_true",
        help="Reproduce the exploratory maps 62000–62127 without the second run",
    )
    parser.add_argument(
        "--recovery",
        action="store_true",
        help="Evaluate the blocked-motion fallback on 66000–66127",
    )
    args = parser.parse_args()
    if args.recovery and args.pilot_only:
        parser.error("--recovery and --pilot-only are separate experiments")
    if args.recovery:
        evaluate(
            args.run,
            args.out,
            args.previous,
            args.reference,
            None,
            66000,
            recovery=True,
        )
    elif args.pilot_only:
        evaluate(args.pilot, args.out, args.previous, args.reference, None, 62000)
    else:
        evaluate(args.run, args.out, args.previous, args.reference, args.pilot, 64000)
