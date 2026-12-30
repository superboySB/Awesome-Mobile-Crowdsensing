"""Re-run only the task on this branch and audit its published artifacts."""

import argparse
import csv
import json
from pathlib import Path

import jax
import numpy as np

from . import task
from .preview import svg
from .train import digest


def rounded(x):
    array = np.asarray(x)
    if array.dtype.kind == "f":
        array = np.round(array.astype(float), 7)
    return array.tolist()


def audit_checkpoint(folder):
    config = json.loads((folder / "config.json").read_text())
    if not (config.get("stabilized") and config["eta"] > 0):
        raise ValueError(f"Expected a {task.ALGORITHM} checkpoint")
    timing = json.loads((folder / "run.json").read_text())
    checkpoint = folder / "best.npz"
    if digest(checkpoint) != timing["sha256"]:
        raise ValueError(f"Model digest mismatch {checkpoint}")
    if digest(folder / "emd.npz") != timing["emd_sha256"]:
        raise ValueError("Invalid prediction model")
    with np.load(checkpoint, allow_pickle=False) as model:
        if not all(np.isfinite(v).all() for v in model.values()):
            raise ValueError("Non-finite model")
        step = int(model["step"])
        score = float(model["score"])
    with np.load(folder / "emd.npz", allow_pickle=False) as predictor:
        if int(predictor["step"]) != step or not all(
            np.isfinite(v).all() for v in predictor.values()
        ):
            raise ValueError("EMD must be finite and paired with the selected policy")
    with (folder / "validation.csv").open() as f:
        rows = list(csv.DictReader(f))
    budget = config["rounds"] * config["worlds"] * task.STEPS
    if int(rows[-1]["transitions"]) != budget:
        raise ValueError("Training budget mismatch")
    selected = max(rows, key=lambda r: float(r["score"]))
    if step != int(selected["round"]) or not np.isclose(
        score, float(selected["score"])
    ):
        raise ValueError("Wrong checkpoint selected from validation curve")
    return config, step, budget


def record(folder):
    config, selected, budget = audit_checkpoint(folder)
    tape = task.capture(folder, config)
    state, sites, balance, series, fields, walls, pads, radius, scores = jax.device_get(
        tape
    )
    balance = np.asarray(balance, float)
    frames = []
    for t in range(task.STEPS + 1):
        changed = np.flatnonzero(balance[t] != balance[max(t - 1, 0)])
        spent = (balance[max(t - 1, 0)] - balance[t]) @ np.asarray(sites[:, 2], float)
        frames.append(
            {
                "t": t,
                "pos": rounded(state.pos[t]),
                "battery": rounded(state.energy[t]),
                "updated": [[int(idx), rounded(balance[t, idx])] for idx in changed],
                "collected": round(float(spent), 7),
                "metrics": {k: rounded(v[t]) for k, v in series.items()},
                **{k: rounded(v[t]) for k, v in fields.items()},
            }
        )
    trace = {
        "branch": task.BRANCH,
        "algorithm": task.ALGORITHM,
        "seed": task.SEED,
        "checkpoint": str(folder / "best.npz"),
        "sha256": digest(folder / "best.npz"),
        "training_seed": config["seed"],
        "predictor": str(folder / "emd.npz"),
        "predictor_sha256": digest(folder / "emd.npz"),
        "selected": selected,
        "training_steps": budget,
        "title": task.TITLE,
        "description": task.SUBTITLE,
        "map": f"Held-out map {task.MAP_SEED}",
        "map_seed": task.MAP_SEED,
        "capacity": task.CAPACITY,
        "radius": float(radius),
        "sites": rounded(sites),
        "walls": rounded(walls),
        "stations": rounded(pads),
        "metrics": {k: float(v[0]) for k, v in scores.items()},
        "frames": frames,
    }
    np.testing.assert_allclose(
        frames[-1]["metrics"]["efficiency"], trace["metrics"]["efficiency"], atol=1e-5
    )
    if (
        abs(
            sum(f["collected"] for f in frames) / sites[:, 2].sum()
            - trace["metrics"]["collection"]
        )
        > 0.00005
    ):
        raise ValueError(
            "Recorded sample deltas do not reconcile with the final collection ratio"
        )
    return trace


def render(trace):
    raw = json.dumps(
        trace, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).replace("<", "\\u003c")
    page = Path(__file__).with_name("task.html").read_text().replace("/*TRACE*/", raw)
    return {"trace.json": raw + "\n", "replay.html": page, "preview.svg": svg(trace)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", type=Path, help="Generate a fresh replay at this location"
    )
    parser.add_argument("--model", type=Path, default=task.DEFAULT)
    args = parser.parse_args()
    trace = record(args.model)
    artifacts = render(trace)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
        for filename, contents in artifacts.items():
            (args.write / filename).write_text(contents)
    else:
        for filename, contents in artifacts.items():
            if (Path("showcase") / filename).read_text() != contents:
                raise ValueError(
                    f"Published {filename} differs from checkpoint inference"
                )
    print(
        task.BRANCH, trace["sha256"], len(trace["frames"]), "frames", trace["metrics"]
    )


if __name__ == "__main__":
    main()
