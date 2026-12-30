"""Paired efficiency differences using stored deployment seed order."""

import argparse
import json
from pathlib import Path

import numpy as np

from .__main__ import NAMES


def paired(root):
    summary = json.loads((root / "results.json").read_text())
    samples = {}
    for name in ("gain", "full"):
        with np.load(root / f"{name}.npz", allow_pickle=False) as saved:
            samples[name] = saved["test"]
        np.testing.assert_allclose(
            samples[name].mean(0), [summary[name]["shifted"][k] for k in NAMES], rtol=1e-5
        )
    score = NAMES.index("efficiency")
    delta = samples["gain"][:, score] - samples["full"][:, score]
    return {
        "n": len(delta),
        "difference": float(delta.mean()),
        "paired_se": float(delta.std(ddof=1) / np.sqrt(len(delta))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path, nargs="+")
    for directory in parser.parse_args().path:
        print(directory, paired(directory))
