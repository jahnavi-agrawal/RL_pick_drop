"""Replay a saved checkpoint: in the MuJoCo viewer, or as an MP4.

    python robochef/visualization/replay.py --run ppo_pick_place_cup_seed0 --stage final
    python robochef/visualization/replay.py --run ppo_pick_place_cup_seed0 --stage early --video out.mp4
    python robochef/visualization/replay.py --list

Stages: initial, early, mid, final (or best / latest). The task's pinned demo
episode is used unless --random is given. On macOS the viewer needs `mjpython`.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from robochef.environments.kitchen_env import KitchenEnv  # noqa: E402
from robochef.monitoring.checkpoint_manager import load_policy  # noqa: E402
from robochef.paths import MODELS_DIR  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run")
    p.add_argument("--stage", default="final")
    p.add_argument("--video", type=Path)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--random", action="store_true", help="random goals instead of the pinned demo")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--list", action="store_true")
    a = p.parse_args()

    if a.list or not a.run:
        for d in sorted(MODELS_DIR.glob("*/stages")):
            print(f"{d.parent.name:40s} {' '.join(sorted(x.stem for x in d.glob('*.zip')))}")
        return 0

    policy = load_policy(a.run, a.stage)
    task = policy.info["task"]
    if a.video:
        from robochef.monitoring.video_recorder import record_episode
        options = {} if a.random else None
        print(record_episode(policy, task, a.video, seed=a.seed, options=options))
        return 0

    env = KitchenEnv(task=task, render_mode="human")
    demo = None if a.random else dict(env._task_cfg.get("demo", {}))
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=a.seed + ep, options=demo)
        done, total, info = False, 0.0, {}
        while not done:
            obs, r, term, trunc, info = env.step(policy.act(obs))
            total += r
            done = term or trunc
            time.sleep(1 / 25)
        print(f"episode {ep}: reward {total:.1f}, success {info.get('is_success')}")
    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
