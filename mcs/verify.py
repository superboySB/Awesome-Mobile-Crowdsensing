"""Audit the published episode without downloading data or importing upstream code."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cubic import show

from .train import digest


def verify(root=Path("showcase"), infer=False):
    root = Path(root)
    data = json.loads((root / "trace.json").read_text())
    expected = {
        "branch": show.BRANCH,
        "algorithm": show.ALGORITHM,
        "seed": show.SEED,
        "checkpoint": show.CHECKPOINT,
        "sha256": digest(show.CHECKPOINT),
    }
    for key, value in expected.items():
        if data[key] != value:
            raise ValueError(f"Unexpected {key} in {root}")
    meta = json.loads(Path(show.CHECKPOINT).with_name("timing.json").read_text())
    if expected["sha256"] != meta["sha256"]:
        raise ValueError("Checkpoint differs from training record")
    if [frame["step"] for frame in data["frames"]] != list(range(show.STEPS + 1)):
        raise ValueError("Missing or out-of-order steps")
    show.audit(data)
    with Path(show.CHECKPOINT).with_name("episodes.csv").open() as stream:
        reference = next(
            r
            for r in csv.DictReader(stream)
            if (r["group"], r["trial"], r["policy"]) == ("local", "0", "trained")
        )
    for name, value in data["metrics"].items():
        np.testing.assert_allclose(value, float(reference[name]), atol=1e-5)
    if infer:
        measured = show.record()
        if dict(measured, **expected) != data:
            raise ValueError("Inference differs from trace. Check backend and numerical versions.")
    for name, text in show.render(data).items():
        if (root / name).read_bytes() != text.encode("utf8"):
            raise ValueError(f"Stale or damaged {name} in {root}")
    print(data["branch"], data["sha256"], len(data["frames"]), "frames verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default="showcase")
    parser.add_argument(
        "--infer", action="store_true", help="Re-run the published checkpoint using local inputs"
    )
    verify(**vars(parser.parse_args()))
