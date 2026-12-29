import jax
import numpy as np
import pytest

from mcs.episode import evaluate
from mcs.policy import actor
from mcs.world import Config, World


@pytest.mark.parametrize(
    "cfg",
    [
        Config(
            city="sf",
            mode="arrival",
            horizon=10,
            interval=4,
            cars=1,
            drones=2,
            charging=True,
            road=True,
            radio="scheduled",
            pd=True,
        ),
        Config(city="kaist", road=True, road_map=2, horizon=8, interval=2),
    ],
)
def test_scenarios_with_compound_constraints(cfg):
    w = World(cfg)
    result = jax.jit(evaluate(w))(actor(9), jax.random.key(1))
    assert np.isfinite(list(result.values())).all()
    assert 0 <= result["response"] <= 1
    if cfg.radio == "scheduled":
        assert result["collected"] <= 8
