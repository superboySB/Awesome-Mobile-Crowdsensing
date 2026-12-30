"""Chronological ranking and aggregate-only reporting without user identifiers."""

import csv
import json
from html import escape

import jax
import jax.numpy as j
import numpy as np

from mcs.train import digest, load, write_json

from . import data, model, train


def baselines(dataset):
    items = train.split(dataset, "none", "test")
    seq, counts, _ = items
    dist = data.bounds(dataset["time"])["train"]
    global_frequency = np.bincount(dataset["label"][dist], minlength=data.CLASSES)
    # Break empty and unseen-category ties by the training-only global frequency.
    global_frequency = j.array(global_frequency / global_frequency.sum())
    recent = jax.nn.one_hot(seq[:, 0].astype(j.int32) - 1, data.CLASSES)
    history = (recent * j.exp(-0.25 * j.arange(data.LENGTH)[::-1])[:, None]).sum(1)
    return {
        "global_count": j.broadcast_to(global_frequency, counts.shape),
        "last": recent[:, -1] + global_frequency,
        "frequency": counts + global_frequency,
        "decay": history + 0.00001 * global_frequency,
        "prior": j.log(0.5 + counts) + 0.4 * j.log1p(4 * history) + 0.00001 * global_frequency,
    }


def restore(path, checksum):
    metadata = json.loads((path / "config.json").read_text())
    timing = json.loads((path / "timing.json").read_text())
    cfg = train.Config(**metadata["training"])
    sha = digest(path / "best.npz")
    if sha != timing["best_sha256"] or metadata["dataset"] != checksum:
        raise ValueError("Incompatible model or data")
    initial = model.init(cfg.seed, cfg.adaptive)
    p = load(path / "best.npz", initial)
    with np.load(path / "best.npz", allow_pickle=False) as saved:
        details = dict(step=int(saved["step"]), sha256=sha, **metadata["training"])
    return cfg, initial, p, details


def summarize(scores, labels, months):
    table = {}
    monthly = []
    category = []
    for name, metrics in scores.items():
        row = {k: float(values.mean(dtype=np.float64)) for k, values in metrics.items()}
        # Every review supplies one relevant category. This is the F1@k used by SIMS.
        row.update({f"f1_{k}": 2.0 * row[f"top{k}"] / (k + 1) for k in range(1, 6)})
        recalls = []
        for i in range(data.CLASSES):
            take = labels == i
            if not take.any():
                continue
            recalls.append(metrics["top1"][take].mean(dtype=np.float64))
            if take.sum() >= 20:
                category.append(
                    {"policy": name, "category": i + 1, "events": int(take.sum()), "top1": recalls[-1]}
                )
        row["macro_recall"] = float(np.mean(recalls))
        row["delta_frequency"] = float(
            (metrics["mrr"] - scores["frequency"]["mrr"]).mean(dtype=np.float64)
        )
        if "personal" in scores:
            row["delta_personal"] = float(
                (metrics["mrr"] - scores["personal"]["mrr"]).mean(dtype=np.float64)
            )
        table[name] = row
        for month in np.unique(months):
            take = months == month
            monthly.append(
                {
                    "policy": name,
                    "month": str(month),
                    "events": int(take.sum()),
                    "mrr": float(metrics["mrr"][take].mean()),
                    "top1": float(metrics["top1"][take].mean()),
                }
            )
    return table, monthly, category


def write_csv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(out, paths):
    dataset = data.arrays()
    checksum = data.digest(dataset)
    test = data.bounds(dataset["time"])["test"]
    labels = dataset["label"][test]
    months = dataset["time"][test].astype("datetime64[s]").astype("datetime64[M]")
    scores = {}

    def add(name, logits):
        if name in scores:
            raise ValueError("Duplicate policy name")
        scores[name] = jax.device_get(train.ranking(logits, j.asarray(labels)))
        print(
            f"{name:14s} MRR {scores[name]['mrr'].mean():.5f} top1 {scores[name]['top1'].mean():.2%} top5 {scores[name]['top5'].mean():.2%}"
        )

    for name, output in baselines(dataset).items():
        add(name, output)
    metadata = {}
    predictors = {}
    for i, path in enumerate(paths):
        cfg, initial, p, details = restore(path, checksum)
        items = train.split(dataset, cfg.graph, "test", cfg.adaptive)
        shape = cfg.dnc, cfg.profile, cfg.adaptive
        if shape not in predictors:
            predictors[shape] = train.predictor(cfg)
        fn = predictors[shape]
        if i == 0:
            add("initial", train.logits(initial, fn, items))
        add(path.name, train.logits(p, fn, items))
        metadata[path.name] = details
    table, monthly, category = summarize(scores, labels, months)
    out.mkdir(parents=True, exist_ok=False)
    groups = {}
    for name, detail in metadata.items():
        key = tuple((k, v) for k, v in detail.items() if k not in ("step", "sha256", "seed"))
        groups.setdefault(key, []).append(name)
    by_seed = {}
    for names in groups.values():
        if len(names) < 2:
            continue
        seeds = [metadata[n]["seed"] for n in names]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Found repeated seeds in replicates of one configuration")
        by_seed[names[0]] = {"models": names, "seeds": seeds}
        for metric in ("mrr", "top1", "top5"):
            values = [table[n][metric] for n in names]
            by_seed[names[0]][metric] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
            }
    write_json(
        out / "summary.json",
        {
            "dataset": checksum,
            "targets": len(labels),
            "models": metadata,
            "scores": table,
            "replicates": by_seed,
        },
    )
    write_csv(out / "monthly.csv", monthly)
    write_csv(out / "categories.csv", category)
    with (paths[0] / "validation.csv").open() as f:
        curve = list(csv.DictReader(f))
    (out / "results.svg").write_text(chart(table, curve))


def chart(table, curve):
    h = max(400, len(table) * 30 + 132)
    bars = []
    for i, (name, row) in enumerate(table.items()):
        y = 96 + i * 30
        color = (
            "#126a63" if name == "peer" else ("#ad6724" if name in ("trust", "replica") else "#48688a")
        )
        bars.append(
            f'<text x="28" y="{y + 13}">{escape(name)}</text><rect x="156" y="{y}" width="{row["mrr"] * 346:.1f}" height="15" fill="{color}"/><text x="381" y="{y + 13}">{row["mrr"]:.4f}</text>'
        )
    values = [float(v["mrr"]) for v in curve]
    lo, hi = min(values), max(values)
    end = int(curve[-1]["step"])
    points = " ".join(
        f"{543 + 316 * int(c['step']) / max(end, 1):.1f},{309 - 192 * (v - lo) / max(hi - lo, 0.0001):.1f}"
        for c, v in zip(curve, values)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="910" height="{h}" viewBox="0 0 910 {h}">
<rect width="100%" height="100%" fill="#f6f9fc"/>
<g font-size="14" font-family="sans-serif" fill="#233854">
<text x="26" y="38" font-size="22" font-weight="bold">Ciao · next review category · mean reciprocal rank ↑</text>
<text x="28" y="74">Chronological test set</text>
<text x="535" y="74">Validation · first checkpoint series</text>
{"".join(bars)}
<path d="M543 100 V310 H859" fill="none" stroke="#7f97aa"/>
<polyline points="{points}" stroke="#126a63" stroke-width="3" fill="none"/>
<text x="472" y="122">{hi:.4f}</text><text x="472" y="310">{lo:.4f}</text>
<text x="537" y="334">0</text><text x="667" y="334">Updates</text><text x="824" y="334">{end}</text>
<text x="28" y="{h - 17}">Gold bars use an undated trust snapshot. No identities or individual histories are displayed.</text>
</g></svg>
"""
