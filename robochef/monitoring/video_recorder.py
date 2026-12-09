"""Record short MP4 clips of a policy acting in the kitchen.

The same pinned episode (the task's `demo` options in scene.yaml) is used for
every stage of a run, so the learning-progression videos are comparable.
Recording is optional: if offscreen rendering is unavailable (e.g. a headless
Linux machine without EGL), training carries on without videos.
"""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from robochef.environments.kitchen_env import KitchenEnv

VIDEO_SIZE = (360, 480)   # height, width
VIDEO_FPS = 25


def demo_options(env: KitchenEnv) -> dict:
    return dict(env._task_cfg.get("demo", {}))


def record_episode(policy, task: str, out_path: Path, seed: int = 0, options: dict | None = None,
                   max_steps: int | None = None, camera: str = "overview") -> dict:
    """Run one deterministic episode and save it as an MP4. Returns its outcome."""
    env = KitchenEnv(task=task, render_mode="rgb_array", render_size=VIDEO_SIZE, camera=camera)
    try:
        opts = demo_options(env) if options is None else options
        obs, info = env.reset(seed=seed, options=opts)
        frames = [env.render()]
        total, steps, done = 0.0, 0, False
        limit = max_steps or env.max_episode_steps
        while not done and steps < limit:
            obs, reward, terminated, truncated, info = env.step(policy.act(obs))
            total += reward
            steps += 1
            done = terminated or truncated
            frames.append(env.render())
        # Hold the last frame for a second so the outcome is visible.
        frames.extend([frames[-1]] * VIDEO_FPS)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(out_path), [np.asarray(f) for f in frames], fps=VIDEO_FPS,
                        macro_block_size=8)
        return {"reward": round(total, 3), "success": bool(info.get("is_success", False)),
                "steps": steps, "video": str(out_path)}
    finally:
        env.close()
