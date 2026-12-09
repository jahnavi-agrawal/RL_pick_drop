"""Goal-conditioned pick-and-place of one container (cup, glass or blender jar).

From the home pose the policy must grasp the container, lift it, carry it and
set it down upright at the goal: a named station (coffee outlet, ice
dispenser, serve spot, blender seat) or a point on the table. Training
episodes may start the container at one of its stations (`starts` in
scene.yaml) so the same policy can also fetch it from there, which is what the
recipes need (e.g. take the cup from the coffee outlet to the serve spot).

Reward per step, staged so each stage pays more than the one before:
    reach  0..1      TCP approaches the grasp site
    grasp  1.5       both fingers press on the container
    lift   1.5..2.5  container raised up to 5 cm while held
    carry  2.5..3.5  held container (lifted at least once) moves over the goal (xy)
    placed 5.0       released, upright, resting at the goal within tolerance
minus small penalties for large actions and for touching anything else. The
episode ends (-1) if the container tips over or falls off the table. It does
not end on success: staying placed keeps the top reward, so `is_success` on the
last step means the container stayed where it was put.

A container that was never lifted does not count as placed, so pushing it
along the table to the goal earns nothing.
"""

from __future__ import annotations

import numpy as np

from robochef.skills.base import LIFT_FULL, LIFTED_HEIGHT, SCENERY_PENALTY, Skill, sample_weighted

PLACED_REWARD = 5.0
REST_TOLERANCE = 0.012
UPRIGHT_MIN = 0.95
TIPPED_MAX = 0.5


class PickPlaceSkill(Skill):
    # Container pos (3), grasp site - TCP (3), container up axis (3),
    # goal (3), goal - container (3), grasped flag (1).
    OBS_DIM = 16

    def __init__(self, env, task_cfg):
        super().__init__(env, task_cfg)
        self.obj = task_cfg["object"]
        self.obj_id = env.model.body(self.obj).id
        self.site_id = env.model.site(task_cfg["grasp_site"]).id
        self.starts = task_cfg.get("starts", {"home": 1.0})
        self.goals = task_cfg.get("goals", {"table": 1.0})
        welded = [b for a, b in env.config.get("welds", []) if a == self.obj]
        self.allowed = {self.obj_id} | {env.model.body(b).id for b in welded}
        self.goal = np.array([0.4, 0.0, self.table_z])
        self.goal_name = "table"
        self.rest_z = None
        self.was_lifted = self.reached = self.grasped_once = False

    # ------------------------------------------------------------- set-up
    def _station_free(self, name: str) -> bool:
        pos = self.mech.stations[name]
        return all(np.linalg.norm(p[:2] - pos[:2]) > 0.07 for p in self.container_positions(exclude=(self.obj,)))

    def reset(self, rng, options):
        start = options.get("start") or sample_weighted(self.starts, rng)
        if start == "table":
            xy = self.sample_table_xy(rng, self.container_positions(exclude=(self.obj,)))
            self.mech.place_container(self.obj, [xy[0], xy[1], self.table_z])
        elif start != "home":
            self.mech.place_container(self.obj, self.mech.stations[start])
        if start != "home":
            self.env.settle(30)
        goal = options.get("goal")
        if goal is None:
            here = self.env.body_pos(self.obj)
            bad = [g for g in self.goals if g != "table" and
                   (np.linalg.norm(self.mech.stations[g][:2] - here[:2]) < 0.07 or not self._station_free(g))]
            goal = sample_weighted(self.goals, rng, exclude=bad)
        self.begin({"goal": goal}, rng)

    def begin(self, params, rng=None):
        goal = params.get("goal", "table")
        here = self.env.body_pos(self.obj)
        if isinstance(goal, str) and goal != "table":
            self.goal = self.mech.stations[goal].copy()
            self.goal_name = goal
        else:
            if isinstance(goal, str):  # "table": random free spot
                rng = rng if rng is not None else np.random.default_rng()
                xy = self.sample_table_xy(rng, [here] + self.container_positions(exclude=(self.obj,)))
            else:
                xy = np.asarray(goal, dtype=float)[:2]
            self.goal = np.array([xy[0], xy[1], self.table_z])
            self.goal_name = "table"
        self.rest_z = float(here[2])
        self.was_lifted = self.reached = self.grasped_once = False

    # ------------------------------------------------------------- scoring
    def compute(self) -> dict:
        env = self.env
        obj_pos = env.data.xpos[self.obj_id].copy()
        up = env.data.xmat[self.obj_id].reshape(3, 3)[:, 2].copy()
        site = env.data.site_xpos[self.site_id].copy()
        tcp, _ = env.tcp_pose()
        left, right = self.finger_forces(self.obj_id)
        grasped = left > 0.3 and right > 0.3
        rest_z = self.rest_z if self.rest_z is not None else obj_pos[2]
        lift = float(obj_pos[2] - rest_z)
        reach_dist = float(np.linalg.norm(site - tcp))
        self.reached |= reach_dist < 0.02
        self.grasped_once |= grasped
        if grasped and lift > LIFTED_HEIGHT:
            self.was_lifted = True
        xy_dist = float(np.linalg.norm(obj_pos[:2] - self.goal[:2]))
        upright = float(up[2])
        placed = (self.was_lifted and left < 1e-6 and right < 1e-6
                  and xy_dist < self.goal_tolerance and abs(obj_pos[2] - self.goal[2]) < REST_TOLERANCE
                  and upright > UPRIGHT_MIN)
        return {
            "obj_pos": obj_pos, "up": up, "site": site, "tcp": tcp, "grasped": grasped,
            "lift": lift, "xy_dist": xy_dist, "reach_dist": reach_dist, "upright": upright,
            "placed": placed, "failed": upright < TIPPED_MAX or obj_pos[2] < self.table_z - 0.05,
        }

    def observation(self, s):
        return np.concatenate([
            s["obj_pos"], s["site"] - s["tcp"], s["up"],
            self.goal, self.goal - s["obj_pos"], [float(s["grasped"])],
        ]).astype(np.float32)

    def reward(self, s):
        if s["failed"]:
            return -1.0
        if s["placed"]:
            r = PLACED_REWARD
        else:
            r = 1.0 - np.tanh(4.0 * s["reach_dist"])
            if s["grasped"]:
                r = max(r, 1.5 + min(max(s["lift"], 0.0), LIFT_FULL) / LIFT_FULL)
                if self.was_lifted:
                    r = max(r, 2.5 + 1.0 - np.tanh(10.0 * s["xy_dist"]))
        r -= self.action_penalty(s["tcp"])
        if self.robot_hits_scenery(self.allowed):
            r -= SCENERY_PENALTY
        return float(r)

    def success(self, s):
        return bool(s["placed"])

    def failed(self, s):
        return bool(s["failed"])

    def info(self, s):
        return {
            "grasped": bool(s["grasped"]), "goal": self.goal_name,
            "goal_xy_dist": s["xy_dist"], "object_lift": s["lift"],
            # Sub-skill milestones reached so far this episode (for evaluation).
            "stage_reach": bool(self.reached), "stage_grasp": bool(self.grasped_once),
            "stage_lift": bool(self.was_lifted), "stage_place": bool(s["placed"]),
        }
