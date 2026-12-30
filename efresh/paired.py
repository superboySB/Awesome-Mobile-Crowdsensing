"""Compare the deployed policy with controls on identical demand perturbations."""

import argparse
import json
from pathlib import Path

import numpy as np

from .__main__ import METRICS


def compare(directory):
    def load(name):
        with np.load(directory / f"{name}.npz", allow_pickle=False) as archive:
            values = archive["test"].astype(np.float64)
        if values.shape != (128, len(METRICS)) or not np.isfinite(values).all():
            raise ValueError(f"Invalid evaluation matrix for {name}")
        return values

    learned = load("learned")
    controls = {}
    for name in ["greedy", "initial", "random"]:
        delta = learned - load(name)
        controls[name] = {
            metric: {
                "difference": float(values.mean()),
                "paired_se": float(values.std(ddof=1) / np.sqrt(len(values))),
                "positive": int((values > 0).sum()),
                "negative": int((values < 0).sum()),
            }
            for metric, values in zip(METRICS, delta.T, strict=True)
        }
    return {"seed": 5532, "n": len(learned), "learned_minus": controls}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    print(json.dumps(compare(p.parse_args().directory), indent=2))
