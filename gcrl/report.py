"""Paired deployment estimates, ablations and per-step center-start diagnostics."""

import csv
import json
from dataclasses import replace

import jax
import jax.numpy as j
import numpy as np

from mcs.episode import paired_keys
from mcs.train import digest, load, write_json

from . import learn, model, plan
from .data import traces
from .world import Scenario, World

METHODS = ("random", "hover", "greedy", "beam", "initial", "static", "no_value", "shallow", "gcrl")


def csv_rows(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired(results):
    rows = {}
    ref = np.array(results["greedy"]["aoi"], np.float64)
    for name, values in results.items():
        delta = np.array(values["aoi"], np.float64) - ref
        mean = {k: float(np.mean(v, dtype=np.float64)) for k, v in values.items()}
        mean["delta_greedy"] = float(delta.mean())
        if len(ref) > 1:
            mean["delta_se"] = float(delta.std(ddof=1) / len(ref) ** 0.5)
            mean["win_rate"] = float(np.mean(delta < 0))
        rows[name] = mean
    return rows


def diagnostics(w, p, initial, tape):
    s, _, nxt, _, _ = tape

    @jax.jit
    def estimate(params):
        return jax.vmap(lambda state: model.motion(w, params["motion"], state))(s)

    preds = {
        "static": s.people,
        "constant": s.people + s.velocity,
        "initial": estimate(initial),
        "trained": estimate(p),
    }
    return {
        k: float(np.sqrt(np.square(np.asarray(y - nxt.people)).sum(-1).mean())) for k, y in preds.items()
    }


def restore(path):
    config = json.loads((path / "config.json").read_text())
    w = World(Scenario(**config["world"]))
    cfg = learn.Training(**config["training"])
    initial = model.init(jax.random.key(cfg.seed), gated=bool(cfg.robust_motion))
    if config["sha256"] != w.site.checksum or json.loads((path / "timing.json").read_text())[
        "best_sha256"
    ] != digest(path / "best.npz"):
        raise ValueError("Incorrect trace or model")
    p = load(path / "best.npz", initial)
    return w, cfg, p, initial


def tune(path):
    """Use the fixed validation starts only. Leave training metadata unchanged."""
    w, cfg, p, _ = restore(path)
    xy = j.array(traces(w.site, "validation"))
    keys = paired_keys(80317, cfg.validation)
    rows = []
    for depth, width in [(2, 5), (3, 6), (4, 10), (5, 16), (4, 24)]:

        @jax.jit
        def score(params, bonus, depth=depth, width=width):
            batch = jax.vmap(lambda key: plan.episode(w, params, xy, key, 1.0, 0.0, depth, width, bonus))(
                keys
            )
            return batch["aoi"].mean()

        for bonus in [0.0, 0.05, 0.1, 0.2, 0.4, 0.8]:
            rows.append(
                {"depth": depth, "width": width, "rank_bonus": bonus, "aoi": float(score(p, bonus))}
            )
        print(w.c.campus, depth, width, min(row["aoi"] for row in rows))
    write_json(path / "planner.json", {"sha256": digest(path / "best.npz"), "validation": rows})


def report(path, out, pairs, seed):
    if pairs < 2:
        raise ValueError("At least two trials are required")
    w, cfg, p, initial = restore(path)
    if (path / "planner.json").exists():
        planner = json.loads((path / "planner.json").read_text())
        if planner["sha256"] != digest(path / "best.npz"):
            raise ValueError("Planner selected on a different checkpoint. Re-run tune.")
        settings = min(planner["validation"], key=lambda x: x["aoi"])
        cfg = replace(cfg, **{k: settings[k] for k in ("depth", "width", "rank_bonus")})
    out.mkdir(parents=True, exist_ok=False)
    with np.load(path / "best.npz", allow_pickle=False) as z:
        step = int(z["step"])
    summary = {
        "campus": w.c.campus,
        "cycle": step,
        "pairs": pairs,
        "seed": seed,
        "sha256": digest(path / "best.npz"),
    }
    summary["planner"] = {"depth": cfg.depth, "width": cfg.width, "rank_bonus": cfg.rank_bonus}
    rows = []
    timeline = []
    replays = {}
    for split, n, jitter in [("test", pairs, 1.0), ("full", 1, 0.0)]:
        results = {}
        xy = j.array(traces(w.site, split))
        keys = paired_keys(seed, n)
        for name in METHODS:
            method = "gcrl" if name in ("initial", "shallow") else name
            depth = 1 if name == "shallow" else cfg.depth
            capture = split == "full" or name == "gcrl"

            def trial(params, key, xy=xy, jitter=jitter, depth=depth, method=method, capture=capture):
                return plan.episode(
                    w,
                    params,
                    xy,
                    key,
                    jitter,
                    0.0,
                    depth,
                    cfg.width,
                    cfg.rank_bonus,
                    method,
                    tape=capture,
                )

            run = jax.jit(jax.vmap(trial, (None, 0)))
            chunks = [run(initial if name == "initial" else p, keys[i : i + 8]) for i in range(0, n, 8)]
            output = jax.tree.map(lambda *arr: j.concatenate(arr), *chunks)
            if capture:
                output, tapes = output
                trial0 = jax.tree.map(lambda a: a[0], tapes)
                if split == "test":
                    summary["prediction_rmse"] = diagnostics(w, p, initial, trial0)
                else:
                    prev, action, nxt, reward, info = jax.device_get(trial0)
                    if name in ("greedy", "gcrl"):
                        replays[name] = prev, nxt, info
                    for t in range(len(action)):
                        timeline.append(
                            dict(
                                method=name,
                                step=t + 1,
                                action=int(action[t]),
                                reward=float(reward[t]),
                                **{k: float(v[t]) for k, v in info.items()},
                            )
                        )
            values = results[name] = jax.device_get(output)
            print(w.c.campus, split, name, f"AoI {values['aoi'].mean():.4f}")
            for i in range(n):
                rows.append(
                    dict(split=split, method=name, index=i, **{k: float(v[i]) for k, v in values.items()})
                )
        summary[split] = paired(results)
    write_json(out / "summary.json", summary)
    csv_rows(out / "episodes.csv", rows)
    csv_rows(out / "timeline.csv", timeline)
    from .view import render

    render(w, replays, summary, path / "validation.csv", out)
