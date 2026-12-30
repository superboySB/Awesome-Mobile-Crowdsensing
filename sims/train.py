"""Training and chronological validation with index-stable JAX batches."""

import csv
import itertools
import json
from dataclasses import asdict, dataclass
from time import perf_counter

import jax
import jax.numpy as j
import numpy as np
import optax

from mcs.train import digest, load, save, write_json

from . import data, model


@dataclass(frozen=True)
class Config:
    graph: str = "peer"
    dnc: int = 1
    ae: float = 0.1
    profile: int = 1
    seed: int = 1
    updates: int = 4000
    batch: int = 128
    every: int = 400
    lr: float = 0.001
    adaptive: int = 0

    def __post_init__(self):
        if self.adaptive not in (0, 1):
            raise ValueError("Use --adaptive 0 or 1")
        if (
            self.graph not in ("peer", "trust", "none")
            or self.dnc not in (0, 1)
            or self.profile not in (0, 1)
        ):
            raise ValueError("Invalid encoder or social view")
        if self.ae < 0 or min(self.updates, self.batch, self.every, self.lr) <= 0:
            raise ValueError("Invalid training settings")


def trends(dataset):
    """Daily popularity of past eligible reviews. Never inspect same-day labels."""
    stamps = dataset["time"]
    boundaries = np.r_[0, np.flatnonzero(np.diff(stamps)) + 1, len(stamps)]
    mass = np.zeros(data.CLASSES, np.float64)
    out = np.empty((len(stamps), data.CLASSES), np.float32)
    last = stamps[0]
    for i, k in itertools.pairwise(boundaries):
        mass *= 0.5 ** ((int(stamps[i]) - int(last)) / (30 * 86400))
        out[i:k] = np.log((1 + mass) / (data.CLASSES + mass.sum()))
        mass += np.bincount(dataset["label"][i:k], minlength=data.CLASSES)
        last = stamps[i]
    return out


def split(dataset, graph, name, adaptive=0):
    s = data.bounds(dataset["time"])[name]
    views = {"none": [0], "trust": [0, 1, 2, 3, 4, 5], "peer": [0, 6, 7, 8, 9, 10]}[graph]
    profile = dataset["profile"][s]
    if adaptive:
        profile = np.concatenate((profile, trends(dataset)[s]), -1).astype(np.float32)
    return tuple(j.asarray(v) for v in (dataset["sequence"][s][:, views], profile, dataset["label"][s]))


def build(cfg):
    p = model.init(cfg.seed, cfg.adaptive)
    opt = optax.chain(
        optax.clip_by_global_norm(2.0),
        optax.adamw(
            optax.linear_schedule(cfg.lr, cfg.lr * 0.1, cfg.updates), eps=1e-5, weight_decay=1e-6
        ),
    )

    @jax.jit
    def update(state, key, train):
        p, adam = state
        ids = jax.random.randint(key, (cfg.batch,), 0, len(train[-1]))
        batch = tuple(x[ids] for x in train)
        (_, stats), grad = jax.value_and_grad(lambda q: model.objective(q, batch, cfg), has_aux=True)(p)
        change, adam = opt.update(grad, adam, p)
        return (optax.apply_updates(p, change), adam), stats

    return (p, opt.init(p)), update


def ranking(logits, target):
    # Stable category order resolves exact ties in count baselines.
    truth = j.take_along_axis(logits, target[:, None], -1)
    rank = 1 + (
        (logits > truth) | ((logits == truth) & (j.arange(logits.shape[-1]) < target[:, None]))
    ).sum(-1)
    return dict(mrr=1.0 / rank, **{"top" + str(i): (rank <= i).astype(j.float32) for i in range(1, 6)})


def predictor(cfg):
    @jax.jit
    def predict(p, seq, counts):
        return model.classify(p, seq, counts, cfg)[0]

    return predict


def logits(p, predict, items, chunk=512):
    seq, counts, _ = items
    chunks = []
    for i in range(0, len(seq), chunk):
        x = seq[i : i + chunk]
        n = len(x)
        y = counts[i : i + chunk]
        if n < chunk:
            x = j.pad(x, ((0, chunk - n), (0, 0), (0, 0)))
            y = j.pad(y, ((0, chunk - n), (0, 0)))
        chunks.append(predict(p, x, y)[:n])
    return j.concatenate(chunks)


def run(cfg, out, resume=False, until=None):
    stop = cfg.updates if until is None else until
    if not 1 <= stop <= cfg.updates:
        raise ValueError("Stopping point outside schedule")
    dataset = data.arrays()
    metadata = {"training": asdict(cfg), "dataset": data.digest(dataset)}
    training = split(dataset, cfg.graph, "train", cfg.adaptive)
    validation = split(dataset, cfg.graph, "validation", cfg.adaptive)
    state, update = build(cfg)
    predict = predictor(cfg)
    key = jax.random.key(cfg.seed + 1024)
    out.mkdir(parents=True, exist_ok=resume)
    config, latest, best, log = (
        out / "config.json",
        out / "last.npz",
        out / "best.npz",
        out / "validation.csv",
    )
    start, rows, elapsed, score = 0, [], 0.0, -np.inf
    if resume:
        if metadata != json.loads(config.read_text()):
            raise ValueError("Incompatible experiment")
        state = load(latest, state)
        with np.load(latest, allow_pickle=False) as old:
            start = int(old["step"]) + 1
            elapsed = float(old["train_s"])
            score = float(old["score"])
        with log.open() as f:
            rows = [row for row in csv.DictReader(f) if int(row["step"]) < start]
        if start > stop:
            raise ValueError("No remaining updates")
    else:
        write_json(config, metadata)
    tick = perf_counter()
    update.lower(state, key, training).compile()
    predict.lower(state[0], validation[0][:512], validation[1][:512]).compile()
    compile_s = perf_counter() - tick
    print(out, jax.devices()[0], f"compile {compile_s:.2f}s")
    for i in range(start, stop + 1):
        stats = {"ce": 0.0, "ae": 0.0, "accuracy": 0.0}
        if i:
            tick = perf_counter()
            state, stats = update(state, jax.random.fold_in(key, i), training)
            jax.block_until_ready(stats)
            elapsed += perf_counter() - tick
        if i % cfg.every == 0 or i == cfg.updates:
            scores = ranking(logits(state[0], predict, validation), validation[-1])
            row = dict(step=i, **{k: float(v) for k, v in stats.items()})
            row.update({k: float(v.mean()) for k, v in scores.items()})
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(row)
            if row["mrr"] > score:
                score = row["mrr"]
                save(best, state[0], step=i, score=score)
            rows.append(row)
            with log.with_suffix(".tmp").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            log.with_suffix(".tmp").replace(log)
            print(
                f"{i:4d} MRR {row['mrr']:.5f} top1 {row['top1']:.2%} top5 {row['top5']:.2%} {elapsed:.2f}s"
            )
        if i % cfg.every == 0 or i == stop:
            save(latest, state, step=i, score=score, train_s=elapsed)
    write_json(
        out / "timing.json",
        {
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "step": stop,
            "compile_s": compile_s,
            "train_s": elapsed,
            "best_mrr": score,
            "best_sha256": digest(best),
        },
    )
