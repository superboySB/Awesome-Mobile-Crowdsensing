import csv

import numpy as np
import pytest

from mcs.learn import Train
from mcs.train import train
from mcs.world import Config, World


def test_resumed_optimizer_has_same_parameters_as_uninterrupted(tmp_path):
    w = World(Config(horizon=4, interval=2, limit=8))
    cfg = Train(batch=2, validation=2, epochs=1, updates=3, every=2)
    run = tmp_path / "resume"
    full = tmp_path / "full"
    train(w, cfg, run, until=1)
    train(w, cfg, run, resume=True)
    train(w, cfg, full)
    for checkpoint in ("last.npz", "best.npz"):
        with np.load(run / checkpoint) as a, np.load(full / checkpoint) as b:
            for field in a:
                if field not in ("train_s", "val_s"):
                    np.testing.assert_allclose(a[field], b[field], rtol=2e-5, atol=2e-5)
    with (run / "validation.csv").open() as f:
        assert [int(r["step"]) for r in csv.DictReader(f)] == [0, 2, 3]
    with pytest.raises(ValueError, match="identical"):
        train(w, Train(batch=2, updates=4), run, resume=True)


def test_mixed_shapes_share_one_optimizer_and_average_validation(tmp_path):
    first = World(Config(horizon=3, limit=4, interval=2, drones=2, cars=1))
    other = World(Config(horizon=3, limit=4, interval=2, drones=1, cars=1))
    cfg = Train(algo="mabptt", team_pg=8, batch=2, validation=2, updates=2, every=2)
    train(first, cfg, tmp_path / "mixture", additional=(other,))
    with (tmp_path / "mixture" / "validation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert int(rows[-1]["team_steps"]) == 12
    for row in rows:
        assert float(row["score"]) == (float(row["domain0_score"]) + float(row["domain1_score"])) / 2
    with pytest.raises(ValueError, match="common horizon"):
        train(first, Train(), tmp_path / "invalid", additional=(other,))
