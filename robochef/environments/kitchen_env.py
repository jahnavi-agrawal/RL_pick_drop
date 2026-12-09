"""KitchenEnv: the kitchen with live appliance mechanics and one active skill.

    env = KitchenEnv(task="pick_place_cup")        # training: one skill per env
    env.begin_skill("button_press", {"button": "brew"})  # task executor: switch skill
                                                          # without resetting the kitchen

`task` names an entry under `tasks:` in scene.yaml, which picks the skill
class and its parameters. The mechanics (coffee machine, ice, blender,
pouring, chopping) run in every task, so a skill is trained in exactly the
kitchen it is later executed in.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from robochef.environments.base_env import KitchenBaseEnv
from robochef.environments.mechanics import KitchenMechanics
from robochef.environments.scene_builder import load_scene_config
from robochef.paths import SCENE_CONFIG
from robochef.skills import SKILLS


def task_names(config_path: str | Path = SCENE_CONFIG) -> list[str]:
    return list(load_scene_config(config_path)["tasks"])


class KitchenEnv(KitchenBaseEnv):
    def __init__(self, task: str = "pick_place_cup", config_path: str | Path = SCENE_CONFIG,
                 render_mode: str | None = None, max_episode_steps: int | None = None, **kwargs):
        tasks = load_scene_config(config_path)["tasks"]
        if task not in tasks:
            raise ValueError(f"Unknown task '{task}'. Available: {', '.join(tasks)}")
        self.task_name = task
        self._task_cfg = tasks[task]
        self._skill_cls = SKILLS[self._task_cfg["skill"]]
        self.EXTRA_ACTION_DIM = self._skill_cls.EXTRA_ACTION_DIM
        self.mechanics: KitchenMechanics | None = None
        self.skill = None
        self._skills: dict = {}
        self._s = None
        self._reset_options: dict = {}
        if max_episode_steps is None:
            max_episode_steps = int(self._task_cfg["max_episode_steps"])
        super().__init__(config_path=config_path, render_mode=render_mode,
                         max_episode_steps=max_episode_steps, **kwargs)

    # ------------------------------------------------------------- set-up
    def _setup(self) -> None:
        self.mechanics = KitchenMechanics(self)
        self.skill = self._skill_cls(self, self._task_cfg)
        self._skills = {self.task_name: self.skill}
        self.active_task = self.task_name

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        # options are passed to the skill, e.g. {"goal": "serve", "start": "home"}
        # or {"button": "brew"}, to pin an episode for evaluation and videos.
        self._reset_options = dict(options or {})
        if self.skill is not self._skills[self.task_name]:  # executor switched skills
            self.skill = self._skills[self.task_name]
            self.active_task = self.task_name
            self.max_episode_steps = int(self._task_cfg["max_episode_steps"])
        return super().reset(seed=seed, options=options)

    def settle(self, steps: int = 30) -> None:
        """Advance physics with the current controls (used after moving objects at reset)."""
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)

    # -------------------------------------------------------------- hooks
    def _state(self) -> dict:
        if self._s is None:
            self._s = self.skill.compute()
        return self._s

    def _task_reset(self) -> None:
        self.mechanics.reset()
        self._s = None
        self.skill.reset(self.np_random, self._reset_options)
        self.mechanics.reset_tracking()
        self._s = None

    def _after_physics(self) -> None:
        self.mechanics.update()
        self._s = None

    def _task_observation(self) -> np.ndarray:
        return self.skill.observation(self._state())

    def _task_info(self) -> dict:
        s = self._state()
        info = self.skill.info(s)
        info["is_success"] = bool(self.skill.success(s))
        info["events"] = list(self.mechanics.events)
        return info

    def _task_reward(self, info: dict) -> float:
        return float(self.skill.reward(self._state()))

    def _task_terminated(self, info: dict) -> bool:
        return bool(self.skill.failed(self._state()))

    def _apply_extra_action(self, extra: np.ndarray) -> None:
        self.skill.apply_extra_action(extra)

    def _target_rotation(self) -> np.ndarray:
        rot = self.skill.target_rotation()
        return rot if rot is not None else super()._target_rotation()

    # ----------------------------------------------------- task executor
    def begin_skill(self, task: str, params: dict | None = None) -> np.ndarray:
        """Make `task`'s skill active from the current kitchen state; returns its observation.

        The kitchen is not reset. Used by the task executor to chain learned skills."""
        cfg = self.config["tasks"][task]
        if task not in self._skills:
            self._skills[task] = SKILLS[cfg["skill"]](self, cfg)
        self.skill = self._skills[task]
        self.active_task = task
        self.skill.begin(dict(params or {}), self.np_random)
        self.max_episode_steps = int(cfg["max_episode_steps"])
        self._elapsed = 0
        self._target_pos, self._target_yaw = self.tcp_pose()
        self._s = None
        return self._observation()

    def skill_success(self) -> bool:
        return bool(self.skill.success(self._state()))

    def skill_failed(self) -> bool:
        return bool(self.skill.failed(self._state()))
