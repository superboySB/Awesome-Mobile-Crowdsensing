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
