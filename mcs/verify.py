"""Check checkpoint identities, selection, decision budgets and raw paired results."""

import csv
import json
from pathlib import Path

import numpy as np

from .train import digest, load


def verify(root):
    hashes = set()
    total = 0
    models = sorted(path for path in root.glob("*/*/*/best.npz") if path.parent.name.isdecimal())
    for model in models:
        folder = model.parent
        timing = json.loads((folder / "timing.json").read_text())
        cfg = json.loads((folder / "config.json").read_text())
        steps = cfg["world"]["horizon"] * cfg["train"]["batch"] * cfg["train"]["updates"]
        if timing["sha256"] != digest(model) or steps != timing["team_steps"]:
            raise ValueError(model)
        if not all(np.isfinite(v).all() for layer in load(model) for v in layer):
            raise ValueError(model)
        with (folder / "validation.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        top = max(rows, key=lambda r: float(r["score"]))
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
        with path.with_name("episodes.csv").open() as stream:
            raw = list(csv.DictReader(stream))
        for name, metrics in info["methods"].items():
            if metrics["sha256"]:
                referenced.add(metrics["sha256"])
            rows = [r for r in raw if r["method"] == name]
            if [int(r["index"]) for r in rows] != list(range(info["count"])):
                raise ValueError(path)
            for field in rows[0].keys() - {"method", "index"}:
                np.testing.assert_allclose(metrics[field], np.mean([float(r[field]) for r in rows]))
    if referenced != hashes or not models or not reports:
        raise ValueError("Report / actor mismatch")
    print(
        f"Verified {len(models)} selected actors, {total:,} team steps and {len(reports)} paired reports."
    )


if __name__ == "__main__":
    verify(Path("release"))
