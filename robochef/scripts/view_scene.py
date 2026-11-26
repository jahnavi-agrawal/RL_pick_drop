"""Open the kitchen scene in the interactive MuJoCo viewer (reset pose).

    python robochef/scripts/view_scene.py

On macOS use `mjpython` instead of `python`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mujoco.viewer  # noqa: E402

from robochef.environments.base_env import KitchenBaseEnv  # noqa: E402


def main():
    env = KitchenBaseEnv()
    env.reset()
    # Hold the arm at its reset targets while the viewer runs.
    mujoco.viewer.launch(env.model, env.data)


if __name__ == "__main__":
    main()
