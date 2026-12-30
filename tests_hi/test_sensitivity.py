import csv
import json
from pathlib import Path

import jax.numpy as j
import numpy as np
import pytest

from hi import maps, sensitivity, world
from mcs.train import digest


def test_assignment_and_capacity_when_both_uavs_prefer_car_zero():
    distances = j.array([[110.0, 120.0], [65.0, 160.0]])
    for mode, pair, width in [
        ("legacy", [0, 0], 20.0),
        ("shared", [0, 0], 10.0),
        ("exclusive", [1, 0], 20.0),
    ]:
        assigned, hop, bandwidth = world.allocation(distances, mode)
        np.testing.assert_array_equal(assigned, pair)
        np.testing.assert_array_equal(hop, distances[j.arange(2), j.array(pair), None])
        assert bandwidth == width
    distinct = j.array([[110.0, 120.0], [160.0, 65.0]])
    for mode in world.RELAY_MODES:
        assigned, _, width = world.allocation(distinct, mode)
        np.testing.assert_array_equal(assigned, [0, 1])
        assert width == 20
    tied = j.full((2, 2), 100.0)
    np.testing.assert_array_equal(world.allocation(tied, "exclusive")[0], [0, 1])
    with pytest.raises(ValueError, match="relay mode"):
        world.allocation(tied, "invalid")


def test_energy_detects_omitted_hover_time():
    m = maps.read("NCSU")
    positions = np.empty((1, 2, 4, 2))
    positions[:, :, :2] = np.asarray(m.bounds) / 2
    positions[:, :, 2:] = np.asarray(m.nodes)[int(m.center)]
    nodes = np.full((1, 2, 2), int(m.center))
    energy = np.array([20 * (79.8563 + 88.6279) * (1 / 1.5e6 + 1 / 2e6) / 2])
    sensitivity.check_energy(m, positions, nodes, energy)
    with pytest.raises(AssertionError):
        sensitivity.check_energy(m, positions, nodes, energy / 2)


@pytest.mark.parametrize("city", ["NCSU", "purdue"])
@pytest.mark.parametrize("scenario", ["static", "moving"])
def test_paired_reports(city, scenario):
    folder = Path("experiments/hi/relay") / city / scenario
    report = json.loads((folder / "results.json").read_text())
    assert report["city"] == city and report["moving"] == (scenario == "moving")
    assert report["device"] == "cpu"
    assert report["original_seed"] == 9832 and report["shifted_seed"] == 9833
    model = Path("experiments/hi") / city / "gain"
    config = json.loads((model / "config.json").read_text())
    assert Path(report["checkpoint"]) == model / "best.npz"
    assert digest(model / "best.npz") == report["sha256"] == config["sha256"]
    assert report["actions"] == config["actions"]
    assert digest(folder / "episodes.csv") == report["episodes_sha256"]
    with (folder / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert report["pairs"] == 128 and len(rows) == 384
    scores = {}
    for mode in world.RELAY_MODES:
        group = [row for row in rows if row["mode"] == mode]
        assert [int(row["trial"]) for row in group] == list(range(128))
        scores[mode] = x = np.array([[float(row[field]) for field in sensitivity.FIELDS] for row in group])
        np.testing.assert_allclose(x[:, 0] * x[:, 1] * (1 - x[:, 2]) / x[:, 3], x[:, 4], rtol=3e-6)
        np.testing.assert_array_equal(x[:, 8], x[:, 6] if mode == "legacy" else np.zeros(128))
        if mode == "exclusive":
            assert not x[:, 6:].any()
        if mode != "legacy":
            changes = x[:, 4] - scores["legacy"][:, 4]
            summary = report["shifted"][mode]
            assert summary["efficiency_wins"] == (changes > 0).sum()
            assert summary["delta"]["efficiency"] == pytest.approx(changes.mean())
            assert summary["paired_se"]["efficiency"] == pytest.approx(changes.std(ddof=1) / np.sqrt(128))
    assert sensitivity.paired(scores) == report["shifted"]


def test_recorded_relay_conflict_and_paired_first_step():
    trace = json.loads(Path("showcase/trace.json").read_text())
    report = json.loads(Path("experiments/hi/relay/NCSU/static/results.json").read_text())
    assert report["sha256"] == trace["sha256"] and report["original_seed"] == trace["seed"]
    original = report["original"]
    legacy = original["legacy"]
    for k, v in trace["metrics"].items():
        assert legacy[k] == v
    steps = trace["frames"][1:]
    assert len(steps) == 100
    shared = sum(f["relay"][0] == f["relay"][1] for f in steps)
    excess = sum(any(sum(a == car for a, _, _ in f["links"]) > 3 for car in (2, 3)) for f in steps)
    assert shared == legacy["same_car_slots"] == 80
    assert excess == legacy["over_three_direct_slots"] == 77
    first = [link for link in steps[0]["links"] if link[0] >= 2]
    assert legacy["step1"]["direct_links"] == first
    assert [p for a, p, _ in first if a == 2] == [14, 17, 92] * 2
    for mode, expected in [("legacy", [120, 0]), ("shared", [60, 0]), ("exclusive", [60, 60])]:
        assert original[mode]["step1"]["assigned_mhz_by_car"] == expected
