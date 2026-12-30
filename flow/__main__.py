"""Train on complete time windows, select by validation RMSE and export predictions."""

import argparse
import csv
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax

from mcs.train import digest, load, save, write_json

from .model import forecast, frames, initial, objective


def windows(x):
    return np.stack([x[i : i + 9] for i in range(len(x) - 8)])


def split(x):
    if (
        x.ndim != 4
        or x.shape[1:] != (32, 32, 2)
        or not np.isfinite(x).all()
        or x.min() < 0
        or len(x) < 60
    ):
        raise ValueError("Need finite, nonnegative 32x32 in/out flow with at least 60 slots")
    return tuple(windows(b) for b in np.split(x, [len(x) * 3 // 5, len(x) * 4 // 5]))


def metrics(x, y):
    e = x - y
    return {
        "rmse": float(np.mean(e**2) ** 0.5),
        "mae": float(np.abs(e).mean()),
        "steps": np.sqrt((e**2).mean(axis=(0, 2, 3, 4))).tolist(),
        "active_rmse": float(np.mean(e[y > 0] ** 2) ** 0.5) if (y > 0).any() else 0.0,
    }


def fit(a, x):
    tr, val, _ = split(x)
    base = x[: len(x) * 3 // 5]
    if a.adaptive:
        # Vary prefix lengths in training. Prefix i ends before the target of window i.
        means = np.cumsum(base, axis=0) / np.arange(1, len(base) + 1)[:, None, None, None]
        priors = j.array(means[3 : 3 + len(tr)], j.float32)
    tr = j.array(tr)
    p = initial(a.seed, a.adaptive)
    opt = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(0.002, a.steps, 0.05))
    )
    state = (p, opt.init(p))

    @jax.jit
    def update(state, step):
        k = jax.random.fold_in(jax.random.key(a.seed), step)
        idx = jax.random.randint(k, (a.batch,), 0, len(tr))
        batch = tr[idx]
        prior = None
        if a.adaptive:
            # Reflect/rotate both axes of history, priors and labels together.
            combined = j.concatenate((priors[idx, None], batch), axis=1)
            axes = jax.random.bernoulli(jax.random.fold_in(k, 1), shape=(3, a.batch, 1, 1, 1, 1))
            combined = j.where(axes[0], combined[:, :, ::-1], combined)
            combined = j.where(axes[1], combined[:, :, :, ::-1], combined)
            combined = j.where(axes[2], combined.swapaxes(2, 3), combined)
            prior, batch = combined[:, 0], combined[:, 1:]

        def loss(p):
            future, _ = forecast(p, batch[:, :4], not a.no_attention, prior, a.density)
            return objective(future, batch[:, 4:])

        p, os = state
        loss, grad = jax.value_and_grad(loss)(p)
        dp, os = opt.update(grad, os, p)
        return (optax.apply_updates(p, dp), os), loss

    check = jax.jit(
        lambda p: forecast(p, j.array(val[:, :4]), not a.no_attention, j.array(base.mean(0)), a.density)[
            0
        ]
    )
    start = time.perf_counter()
    best = np.inf
    with (a.out / "curve.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["step", "validation_rmse", "validation_mae", "training_loss", "seconds"])
        for i in range(a.steps + 1):
            loss = 0.0
            if i:
                state, loss = update(state, i)
            if i % 100 and i < a.steps:
                continue
            scores = metrics(np.array(check(state[0])), val[:, 4:])
            rmse = scores["rmse"]
            elapsed = time.perf_counter() - start
            if not np.isfinite([rmse, float(loss)]).all():
                raise ValueError(i)
            if rmse < best:
                save(a.out / "best.npz", state[0], step=i, rmse=rmse)
                best = rmse
            writer.writerow([i, rmse, scores["mae"], float(loss), elapsed])
            stream.flush()
            print(i, rmse, round(elapsed, 1), flush=True)
    write_json(
        a.out / "config.json",
        {
            "seed": a.seed,
            "steps": a.steps,
            "city": a.city,
            "attention": not a.no_attention,
            "adaptive": a.adaptive,
            "density": a.density,
            "device": jax.devices()[0].device_kind,
            "batch": a.batch,
            "seconds": elapsed,
            "sha256": digest(a.out / "best.npz"),
        },
    )


def calibrate(base, valid, observed, validation_forecast=None, forecast=None):
    """Fit one shared ridge regression for each horizon. Never use a future test frame."""

    def build(history, neural):
        recent = history[:, -1]
        mean = np.broadcast_to(base.mean(0), recent.shape)
        features = [
            np.ones_like(mean),
            mean,
            history.mean(1),
            recent,
            recent[..., ::-1],
            history.mean(1)[..., ::-1],
            mean[..., ::-1],
        ]
        if neural is not None:
            features.append(neural)
        return np.stack(features, -1).astype(float)

    estimates, coefficients = [], []
    for k in range(5):
        matrix = build(valid[:, :4], None if validation_forecast is None else validation_forecast[:, k])
        design = matrix.reshape(-1, matrix.shape[-1])
        targets = valid[:, 4 + k].reshape(-1)
        beta = np.linalg.solve(design.T @ design + 0.1 * np.eye(design.shape[1]), design.T @ targets)
        test = build(observed, None if forecast is None else forecast[:, k])
        estimates.append(np.maximum(0, test @ beta))
        coefficients.append(beta)
    return np.stack(estimates, axis=1).astype(np.float32), np.array(coefficients)


def evaluate(a, x):
    import json

    _, valid, test = split(x)
    history = test[:, :4]
    future = test[:, 4:]
    base = x[: len(x) * 3 // 5]
    predictions = {
        "training-mean": np.broadcast_to(base.mean(0), future.shape),
        "last": np.repeat(history[:, -1:], 5, 1),
        "past-mean": np.repeat(history.mean(1, keepdims=True), 5, 1),
    }
    attention = {}
    for name, att in [("attention", True), ("last-hidden", False)]:
        source = a.adaptive_checkpoint if att and a.adaptive_checkpoint else a.models / name
        info = json.loads((source / "config.json").read_text())
        if digest(source / "best.npz") != info["sha256"] or info["attention"] != att:
            raise ValueError(name)
        p = load(source / "best.npz", initial(0, info.get("adaptive", False)))
        adjusted = info.get("density", False)
        apply = jax.jit(
            lambda p, h, att=att, density=adjusted: forecast(p, h, att, j.array(base.mean(0)), density)
        )
        preds, weights = apply(p, j.array(history))
        predictions[name] = np.asarray(preds)
        attention[name] = np.asarray(weights)
        if att:
            calibration, _ = apply(p, j.array(valid[:, :4]))
            predictions["calibrated"], beta = calibrate(
                base, valid, history, np.asarray(calibration), predictions[name]
            )
    predictions["linear"], linear = calibrate(base, valid, history)
    report = {k: metrics(v, future) for k, v in predictions.items()}
    write_json(a.out / "metrics.json", report)
    np.savez_compressed(
        a.out / "test.npz",
        observed=history,
        truth=future,
        alpha=attention["attention"],
        linear_beta=linear,
        calibrated_beta=beta,
        **predictions,
    )
    print({k: v["rmse"] for k, v in report.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "test"])
    parser.add_argument("--city", choices=["sf", "kaist"], default="sf")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("experiments/flow"))
    parser.add_argument("--no-attention", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--density", action="store_true")
    parser.add_argument(
        "--adaptive-checkpoint",
        type=Path,
        help="Override the attention model directory during evaluation",
    )
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=16)
    a = parser.parse_args()
    if a.density and not a.adaptive:
        parser.error("--density requires --adaptive")
    a.out.mkdir(parents=True, exist_ok=False)
    (fit if a.command == "train" else evaluate)(a, frames(a.city))
