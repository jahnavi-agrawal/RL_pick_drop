"""Press one appliance button (power, brew, milk or blender), then move clear.

The target button is part of the observation (one-hot plus its position), so
one policy presses any of them. In half of the training episodes a container
already stands at the coffee outlet, as it does when a recipe presses brew, so
the policy learns to reach the panel without knocking it over.

Reward per step:
    approach  0..1      TCP approaches a point just above the button
    press     1.5..2.5  TCP over the button and the button travels down
    retreat   2.5..3.5  after a full press, the hand rises clear of the button
    success   4.0       pressed once and now at least 4 cm above it
Pressing a different button or tipping a container over ends the episode with -1.
What the press does (power toggle, brewing) is handled by mechanics.py.
"""

from __future__ import annotations

import numpy as np

from robochef.environments.mechanics import BUTTON_BODIES, BUTTON_SITES, CONTAINERS
from robochef.skills.base import SCENERY_PENALTY, Skill

BUTTONS = ("power", "brew", "milk", "blender")
FULL_TRAVEL = 0.006
CLEAR_HEIGHT = 0.04
SUCCESS_REWARD = 4.0


class ButtonPressSkill(Skill):
    # One-hot button (4), button top (3), top - TCP (3), travel fraction (1), pressed latch (1).
    OBS_DIM = 12

    def __init__(self, env, task_cfg):
        super().__init__(env, task_cfg)
        self.buttons = list(task_cfg.get("buttons", BUTTONS))
        self.clutter_prob = float(task_cfg.get("clutter_prob", 0.0))
        self.site_id = {b: env.model.site(BUTTON_SITES[b]).id for b in BUTTONS}
        self.body_id = {b: env.model.body(BUTTON_BODIES[b]).id for b in BUTTONS}
        self.container_ids = [env.model.body(c).id for c in CONTAINERS]
        self.button = self.buttons[0]
        self.pressed_once = self.reached = False

    def reset(self, rng, options):
        button = options.get("button") or self.buttons[rng.integers(len(self.buttons))]
        clutter = options.get("clutter")
        if clutter is None and rng.random() < self.clutter_prob:
            clutter = CONTAINERS[rng.integers(len(CONTAINERS))]
        if clutter:
            self.mech.place_container(clutter, self.mech.stations["coffee_outlet"])
            self.env.settle(30)
        self.begin({"button": button}, rng)

    def begin(self, params, rng=None):
        self.button = params["button"]
        if self.button not in BUTTONS:
            raise ValueError(f"unknown button '{self.button}'")
        self.pressed_once = self.reached = False

    def compute(self):
        env = self.env
        tcp, _ = env.tcp_pose()
        top = env.data.site_xpos[self.site_id[self.button]].copy()
        travel = self.mech.button_travel(self.button)
        pressed = self.mech.is_pressed(self.button)
        if pressed:  # same travel threshold as the appliance mechanics
            self.pressed_once = True
        self.reached |= float(np.linalg.norm(tcp[:2] - top[:2])) < 0.012
        wrong = any(self.mech.is_pressed(b) for b in BUTTONS if b != self.button)
        tipped = any(env.data.xmat[i].reshape(3, 3)[2, 2] < 0.5 for i in self.container_ids)
        return {
            "tcp": tcp, "top": top, "travel": travel, "pressed": pressed,
            "xy_dist": float(np.linalg.norm(tcp[:2] - top[:2])),
            "height": float(tcp[2] - top[2]),
            "approach_dist": float(np.linalg.norm(tcp - (top + np.array([0, 0, 0.015])))),
            "failed": wrong or tipped,
        }

    def observation(self, s):
        onehot = np.array([b == self.button for b in BUTTONS], dtype=float)
        return np.concatenate([
            onehot, s["top"], s["top"] - s["tcp"],
            [min(-s["travel"] / FULL_TRAVEL, 1.0), float(self.pressed_once)],
        ]).astype(np.float32)

    def success(self, s):
        return bool(self.pressed_once and s["height"] > CLEAR_HEIGHT and not s["pressed"])

    def failed(self, s):
        return bool(s["failed"])

    def reward(self, s):
        if s["failed"]:
            return -1.0
        if self.success(s):
            r = SUCCESS_REWARD
        else:
            r = 1.0 - np.tanh(4.0 * s["approach_dist"])
            if s["xy_dist"] < 0.012:
                r = max(r, 1.5 + min(max(-s["travel"], 0.0) / FULL_TRAVEL, 1.0))
            if self.pressed_once:
                r = max(r, 2.5 + min(max(s["height"], 0.0) / CLEAR_HEIGHT, 1.0))
        r -= self.action_penalty(s["tcp"])
        if self.robot_hits_scenery({self.body_id[self.button]}):
            r -= SCENERY_PENALTY
        return float(r)

    def info(self, s):
        return {"button": self.button, "pressed_once": bool(self.pressed_once),
                "stage_reach": bool(self.reached),
                "stage_press": bool(self.pressed_once)}
