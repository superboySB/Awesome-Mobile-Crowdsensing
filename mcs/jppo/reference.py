"""Export a deterministic reference trajectory from the locally mounted source."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def main():
    sys.path.insert(0, "/reference/code")
    # Observation imports TensorFlow flags but Env actually renders with Draw.
    flags = SimpleNamespace(wall_value=-1, wall_width=4, map_x=16, map_y=16)
    sys.modules["environment_new.environment_new_uav2_charge1.image.flag"] = SimpleNamespace(FLAGS=flags)
    np.int = int  # reference code uses a removed NumPy alias
    from environment_new.environment_new_uav2_charge1.env import Env

    np.random.seed(1)
    env = Env(SimpleNamespace(log=lambda *args: None, full_path="/tmp", time=0))
    rows = []
    for step in range(10):
        a = [1, -1, 1] if step < 8 else [-1, 0, 0]
        b = [1, 1, 0] if step < 5 else [1, 0, -1]
        if step < 3:
            a = b = [1, 0, 0]
        _, reward, _, _, pos, _ = env.step([a, b], step)
        rows.append({"action": [a, b], "pos": pos.tolist(), "energy": env.cur_uav_energy.tolist(),
                     "charged": env.uav_energy_charging.tolist(), "reward": float(reward),
                     "visits": round(env.poi_access_times.sum() * 1000)})
    Path("runs/original.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
