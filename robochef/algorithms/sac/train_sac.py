"""Train SAC (Soft Actor-Critic) on a RoboChef task.

Run from the repository root:

    python robochef/algorithms/sac/train_sac.py --task pick_place_cup          # full run
    python robochef/algorithms/sac/train_sac.py --task pick_place_cup --quick  # smoke test
    python robochef/algorithms/sac/train_sac.py --task pick_place_cup --resume # continue

SAC here is Stable-Baselines3's implementation: a squashed-Gaussian actor,
twin Q-critics with soft-updated target networks, an experience replay buffer
and automatic entropy tuning. Environment, observations, actions, rewards,
episode length and evaluation are identical to PPO.
Uses a CUDA GPU if one is found and falls back to the CPU otherwise.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from robochef.algorithms.common import main  # noqa: E402

if __name__ == "__main__":
    main("sac")
