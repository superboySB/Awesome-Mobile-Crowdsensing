"""Export a charger numerical check from the MIT-licensed upstream source mounted at /reference."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np


def main():
    import gymnasium

    # data_collection4 only constructs spaces.Box and reads these four TensorFlow app flags.
    # Bind their current equivalents. Leave the upstream Env and MapM unchanged.
    sys.path.insert(0, "/reference")
    sys.modules["gym"] = gymnasium
    sys.modules["cv2"] = SimpleNamespace()  # Only accessed by the unused GUI renderer.
    flags = SimpleNamespace(wall_value=-1, wall_width=4, map_x=16, map_y=16)
    sys.modules["experiments.image.flag"] = SimpleNamespace(FLAGS=flags)
    from experiments.crazy_env.data_collection4 import Env

    with TemporaryDirectory() as directory:
        env = Env(SimpleNamespace(log=lambda *args: None, full_path=directory, time=0))
        env.reset()
        rows = []
        for action in [[[-1, 0], [1, 0]], [[-1, 0], [1, 0]], [[0, -1], [0, -1]],
                       [[0, -1], [0, -1]], [[-1, 1], [1, -1]]]:
            _, reward, *_ = env.step(actions=np.array(action, dtype=np.float32))
            rows.append({"action": action, "pos": np.asarray(env.uav)[:, 1:].tolist(), "stock": env.fills_energy_remain.tolist(),
                         "reward": np.asarray(reward).tolist(), "energy": env.energy.tolist(),
                         "collisions": env.walls.tolist(), "visits": round(float(env.maptrack.sum()) * 1000)})
    Path("runs/charging.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
