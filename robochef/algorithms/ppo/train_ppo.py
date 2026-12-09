"""Train PPO on a RoboChef task.

Run from the repository root:

    python robochef/algorithms/ppo/train_ppo.py --task pick_place_cup          # full run
    python robochef/algorithms/ppo/train_ppo.py --task pick_place_cup --quick  # smoke test
    python robochef/algorithms/ppo/train_ppo.py --task pick_place_cup --resume # continue

Uses a CUDA GPU if one is found and falls back to the CPU otherwise.
Shared pipeline (envs, checkpoints, logs, videos): robochef/algorithms/common.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from robochef.algorithms.common import main  # noqa: E402

if __name__ == "__main__":
    main("ppo")
