"""Audit the fixed-planner comparison without needing map downloads."""

import csv
import json
from pathlib import Path

import numpy as np

from mcs.train import digest


def test_fixed_budget_uses_reference_search_and_matching_starts():
    base = Path("experiments/gcrl/gated/ncsu")
    new = base.with_name("ncsu-long")
    fixed = json.loads((new / "fixed.json").read_text())
    original = json.loads((base / "summary.json").read_text())
    for name in ("seed", "pairs", "planner"):
        assert fixed[name] == original[name]
    assert fixed["reference_sha256"] == digest(base / "best.npz")
    assert fixed["sha256"] == digest(new / "best.npz")
    with (base / "episodes.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    candidate = np.array(fixed["episodes"])
    assert len(candidate) == fixed["pairs"]
    np.testing.assert_allclose(candidate.mean(), fixed["challenger_aoi"])
    tuned = json.loads((new / "summary.json").read_text())
    if tuned["planner"] == fixed["planner"]:
        with (new / "episodes.csv").open() as f:
            tuned_aoi = [
                float(r["aoi"]) for r in csv.DictReader(f) if r["split"] == "test" and r["method"] == "gcrl"
            ]
        np.testing.assert_allclose(candidate, tuned_aoi)
    for method in ("gcrl", "beam"):
        paired = [r for r in rows if r["method"] == method]
        assert [int(r["index"]) for r in paired] == list(range(len(candidate)))
        delta = candidate - np.array([float(r["aoi"]) for r in paired])
        stats = fixed["minus_" + method]
        np.testing.assert_allclose(delta.mean(), stats["difference"])
        np.testing.assert_allclose(delta.std(ddof=1) / np.sqrt(len(delta)), stats["paired_se"])
        assert (delta < 0).sum() == stats["better"]
        assert (delta > 0).sum() == stats["worse"]
