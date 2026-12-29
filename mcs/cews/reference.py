"""Test the upstream sparse Env with explicit settings for missing fields."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .world import DIRECTIONS


class Setting:
    def __init__(self, log):
        source = Path("/reference/environment_new/environment_new_uav2_charge2/record.json")
        self.V = json.loads(source.read_text())
        self.V.update(NUM_UAV=2, POWER_INIT=40., INIT_POSITION=[[8., 8.], [8., 8.]], PoI=self.V["PoI"][:100])

    def log(self):
        pass


def main():
    sys.path.insert(0, "/reference")
    sys.modules["environment_new.environment_new_uav2_charge2.env_setting"] = SimpleNamespace(Setting=Setting)
    np.int = int
    from sparse_environment.sparse_environment_uav2_charge2.env import Env

    np.random.seed(1)
    env = Env(SimpleNamespace(log=lambda *args: None, full_path="/tmp", time=0, num_of_step=500))
    rows = []
    for tick in range(10):
        a = 6 if tick < 5 else 0 if tick % 2 else 1
        b = [2, 2, 2, 1, 2, 2, 0, 0, 0, 1][tick]
        charge = [tick >= 5, tick >= 6]
        category = int(charge[0]) + 2 * int(charge[1])
        move = .8 * DIRECTIONS[[a, b]]
        actions = np.column_stack((1 - 2 * np.asarray(charge), move))
        _, reward, _, _, pos, _ = env.step(actions, tick)
        rows.append({"category": category, "heading": [a, b], "pos": pos.tolist(),
                     "energy": env.cur_uav_energy.tolist(), "stock": env.pow_remain_energy.tolist(),
                     "reward": float(reward), "visits": round(float(env.poi_access_times.sum()) * 1000)})
    Path("runs/original.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
