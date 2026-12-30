"""Paired scenario ordering, model identities and training-seed aggregation."""

import csv
import json
from dataclasses import asdict
from xml.etree import ElementTree

import pytest

from mcs import convoy, convoy_report


def small_benchmark(root):
    for case, config in convoy.scenarios().items():
        path = root / f"convoy-{case}"
        path.mkdir()
        methods = {entry.split("=")[0]: {} for entry in convoy.policies(config, "models")}
        info = {"world": asdict(config), "count": 3, "seed": convoy.SEED, "methods": methods}
        (path / "summary.json").write_text(json.dumps(info))
        (path / "reach.json").write_text(json.dumps({"reachable": 1.0}))
        with (path / "episodes.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["method", "index", *convoy.METRICS])
            for name in methods:
                offset = {"Relay-31": 0.0, "Relay-73": 0.1, "Relay-211": 0.5}.get(name, 0.0)
                for i in range(3):
                    writer.writerow([name, i, *([i / 5 + offset] * len(convoy.METRICS))])


def test_paired_differences_and_report_agree(tmp_path):
    small_benchmark(tmp_path)
    stats = convoy.summarize(tmp_path)
    assert len(stats["means"]) == 34
    assert len(stats["contrasts"]) == 54
    team = stats["means"]["4d4c-relay"]
    assert team["Relay"]["response"] == pytest.approx(0.4)
    assert team["Relay73"]["response"] == pytest.approx(0.3)
    pair = next(x for x in stats["contrasts"] if x["to"] == ["4d4c-relay", "Relay"])
    assert pair["paired_scenario_ci95"]["response"] == pytest.approx([0.2, 0.2])
    convoy_report.result_table(tmp_path, stats, convoy.METRICS)
    convoy_report.chart(tmp_path, stats)
    assert "40.00%" in (tmp_path / "convoy.md").read_text()
    assert ElementTree.parse(tmp_path / "convoy.svg").getroot().tag.endswith("svg")
    with (tmp_path / "convoy.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == sum(map(len, stats["means"].values()))


def test_unpaired_trials_and_incomplete_models_fail(tmp_path):
    small_benchmark(tmp_path)
    path = tmp_path / "convoy-4d4c-relay"
    file = path / "episodes.csv"
    original = file.read_text()
    file.write_text(original.replace("Relay-31,0,", "Relay-31,1,"))
    with pytest.raises(ValueError, match="order of trials"):
        convoy.rows(path)
    file.write_text(original)
    report = path / "summary.json"
    data = json.loads(report.read_text())
    data["methods"].pop("Mixed-31")
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Missing seeds"):
        convoy.rows(path)
