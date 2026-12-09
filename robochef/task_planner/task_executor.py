"""Execute a recipe in one continuous kitchen simulation.

For each step:
    Skill    learned: the trained policy for that task acts until the skill
             reports success (or its step limit runs out -> the recipe fails).
    EnsureOn learned: the button policy presses power if the machine is off.
    Wait     scripted mechanics: the robot holds still while an appliance works.
    Check    the drink in a container is inspected.
Between skills the hand is moved back to the home pose with a simple scripted
transit (straight up, then across), because every skill was trained starting
from home. This transit is the only scripted robot motion and is logged as such.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from robochef.environments.kitchen_env import KitchenEnv
from robochef.environments.mechanics import drink_name
from robochef.recipes.coffee_recipes import Check, EnsureOn, Recipe, Skill, Wait
from robochef.task_planner.skill_manager import SkillManager

WAIT_CONDITIONS = {
    "coffee_done": lambda m: "coffee_done" in m.events,
    "milk_done": lambda m: "milk_done" in m.events,
    "ice_added": lambda m: any(e.startswith("ice_added") for e in m.events),
    "blend_done": lambda m: "blend_done" in m.events,
}
SAFE_Z = 0.45
SUCCESS_HOLD = 3          # consecutive steps a skill must report success


@dataclass
class StepResult:
    step: str
    kind: str              # learned | scripted mechanics | scripted transit | check
    ok: bool
    steps: int
    note: str = ""


@dataclass
class RecipeResult:
    recipe: str
    ok: bool
    steps: list[StepResult] = field(default_factory=list)
    drinks: dict = field(default_factory=dict)


class TaskExecutor:
    def __init__(self, skills: SkillManager, render: bool = False, seed: int = 0):
        self.skills = skills
        self.env = KitchenEnv(task="pick_place_cup", render_mode="rgb_array" if render else None,
                              render_size=(360, 480))
        self.render = render
        self.seed = seed
        self.frames: list[np.ndarray] = []

    def close(self):
        self.env.close()

    # --------------------------------------------------------------- moves
    def _step(self, action) -> dict:
        _, _, _, _, info = self.env.step(np.asarray(action, dtype=np.float32))
        if self.render:
            self.frames.append(self.env.render())
        return info

    def _transit_home(self, max_steps: int = 150) -> int:
        """Scripted transit: rise to a safe height, then move over the home position."""
        env = self.env
        home = np.array([0.40, 0.0, 0.50])
        tcp = env.tcp_pose()[0]
        n = 0
        for goal in (np.array([tcp[0], tcp[1], max(tcp[2], SAFE_Z)]), home):
            for _ in range(max_steps):
                target, yaw = env.target_pose
                action = np.zeros(5)
                action[:3] = np.clip((goal - target) / env.position_step, -1, 1)
                action[3] = np.clip(-yaw / env.yaw_step, -1, 1)
                action[4] = 1.0
                info = self._step(action)
                n += 1
                if np.linalg.norm(goal - info["tcp_pos"]) < 0.01:
                    break
        return n

    def _hold(self, steps: int) -> None:
        action = np.zeros(5)
        action[4] = 1.0
        for _ in range(steps):
            self._step(action)

    def _run_skill(self, task: str, params: dict) -> tuple[bool, int, str]:
        policy = self.skills.policy(task)
        obs = self.env.begin_skill(task, params)
        streak, n = 0, 0
        while n < self.env.max_episode_steps:
            info = self._step(policy.act(obs))
            obs = self.env._observation()
            n += 1
            if self.env.skill_failed():
                return False, n, "skill failure (dropped / tipped / spilled / wrong button)"
            streak = streak + 1 if info.get("is_success") else 0
            if streak >= SUCCESS_HOLD:
                return True, n, ""
        return False, n, "step limit reached before success"

    # -------------------------------------------------------------- recipe
    def execute(self, recipe: Recipe) -> RecipeResult:
        env = self.env
        env.reset(seed=self.seed)
        mech = env.mechanics
        result = RecipeResult(recipe.name, ok=False)
        if self.render:
            self.frames = [env.render()]
        for step in recipe.steps:
            label = step.describe()
            if isinstance(step, Skill) or isinstance(step, EnsureOn):
                if isinstance(step, EnsureOn):
                    if mech.machine_on:
                        result.steps.append(StepResult(label, "check", True, 0, "already on"))
                        continue
                    task, params = "button_press", {"button": "power"}
                else:
                    task, params = step.task, step.params
                transit = self._transit_home()
                result.steps.append(StepResult("return to home pose", "scripted transit", True, transit))
                ok, n, note = self._run_skill(task, params)
                result.steps.append(StepResult(label, "learned", ok, n, note))
                if not ok:
                    break
                if isinstance(step, EnsureOn) and not mech.machine_on:
                    result.steps.append(StepResult(label, "check", False, 0, "machine still off"))
                    break
            elif isinstance(step, Wait):
                cond = WAIT_CONDITIONS[step.condition]
                ok, n = False, 0
                action = np.zeros(5)
                action[4] = 1.0
                while n < step.timeout_steps:
                    self._step(action)
                    n += 1
                    if cond(mech):
                        ok = True
                        break
                result.steps.append(StepResult(label, "scripted mechanics", ok, n,
                                               "" if ok else "appliance did not finish"))
                if not ok:
                    break
            elif isinstance(step, Check):
                drink = drink_name(mech.contents[step.container])
                at = True if step.station is None else (mech.container_at(step.station) == step.container)
                ok = drink == step.drink and at
                result.steps.append(StepResult(label, "check", ok, 0,
                                               f"contains {drink}" + ("" if at else f", not at {step.station}")))
                if not ok:
                    break
        else:
            result.ok = True
        self._transit_home()
        self._hold(10)
        result.drinks = {c: drink_name(v) for c, v in mech.contents.items()}
        return result

    def save_video(self, path: Path, fps: int = 25) -> None:
        import imageio.v2 as imageio
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(path), self.frames, fps=fps, macro_block_size=8)
