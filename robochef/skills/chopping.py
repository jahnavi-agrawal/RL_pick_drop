"""Chop the carrot: grasp the knife, lift it out of its holder, bring the blade
over the carrot and make `required` downward chops at different places.

Whether a blade hit counts as a chop is decided by mechanics.py (knife held,
blade upright and across the carrot, edge moving down at an uncut segment
boundary, blade lifted again since the last chop). The carrot then splits
there. The policy is never told how to move; it only sees the knife pose, the
next suggested cut position and how many chops are done.

Reward per step:
    reach     0..1      TCP approaches the knife handle
    grasp     1.5       both fingers on the handle
    lift      1.5..2.5  knife raised out of the holder
    position  2.5..3.5  blade edge approaches a point 3 cm above the next cut
                        (the cut itself once the blade is directly over it and re-armed)
    progress  +1.5 per chop done, +3 on the step a chop happens
    success   3.5 + 1.5 * required + 1
Penalties: dropping the knife ends the episode (-2); hitting the board hard,
touching anything except the knife, and large actions cost a little.
Tapping without a valid chop earns nothing.
"""

from __future__ import annotations

import numpy as np

from robochef.skills.base import LIFT_FULL, LIFTED_HEIGHT, SCENERY_PENALTY, Skill

CUT_ORDER = (2, 0, 4, 1, 3)   # spread the cuts along the carrot
HOVER = 0.03
HARD_HIT_N = 15.0


class ChopSkill(Skill):
    # Knife grasp site (3), site - TCP (3), knife x axis (3), knife z axis (3),
    # edge (3), next cut (3), edge - next cut (3), chop fraction (1), armed (1), grasped (1).
    OBS_DIM = 24

    def __init__(self, env, task_cfg):
        super().__init__(env, task_cfg)
        m = env.model
        self.knife_id = m.body("knife").id
        self.board_id = m.body("cutting_board").id
        self.grasp_site = m.site("knife_grasp").id
        self.required = int(env.config["mechanics"]["chop"]["required"])
        self.success_reward = 3.5 + 1.5 * self.required + 1.0
        self.rest_z = None
        self.was_lifted = self.grasped_once = self.dropped = False

    def begin(self, params, rng=None):
        self.required = int(params.get("chops", self.required))
        self.success_reward = 3.5 + 1.5 * self.required + 1.0
        self.rest_z = float(self.env.body_pos("knife")[2])
        self.was_lifted = self.grasped_once = self.dropped = False

    def next_cut(self) -> np.ndarray:
        bounds = self.mech.carrot_boundaries()
        for b in CUT_ORDER:
            if b not in self.mech.cuts:
                return bounds[b]
        return bounds[2]

    def compute(self):
        env = self.env
        tcp, _ = env.tcp_pose()
        site = env.data.site_xpos[self.grasp_site].copy()
        rot = env.data.xmat[self.knife_id].reshape(3, 3)
        knife_pos = env.data.xpos[self.knife_id]
        edge = env.site_pos("knife_edge")
        target = self.next_cut()
        grasped = self.holds(self.knife_id)
        self.grasped_once |= grasped
        lift = float(knife_pos[2] - (self.rest_z if self.rest_z is not None else knife_pos[2]))
        if grasped and lift > LIFTED_HEIGHT:
            self.was_lifted = True
        if self.was_lifted and not grasped and not self.touches(self.knife_id):
            self.dropped = True
        armed = self.mech.chop_armed
        over_cut = float(np.linalg.norm(edge[:2] - target[:2])) < 0.01
        aim = target if (armed and over_cut) else target + np.array([0, 0, HOVER])
        return {
            "tcp": tcp, "site": site, "x_axis": rot[:, 0].copy(), "z_axis": rot[:, 2].copy(),
            "edge": edge, "target": target, "grasped": grasped, "lift": lift, "armed": armed,
            "reach_dist": float(np.linalg.norm(site - tcp)),
            "aim_dist": float(np.linalg.norm(edge - aim)),
            "chops": len(self.mech.cuts), "chopped_now": self.mech.chopped_this_step,
            "board_force": env.contact_force({self.knife_id}, {self.board_id}),
        }

    def observation(self, s):
        return np.concatenate([
            s["site"], s["site"] - s["tcp"], s["x_axis"], s["z_axis"], s["edge"], s["target"],
            s["edge"] - s["target"],
            [s["chops"] / self.required, float(s["armed"]), float(s["grasped"])],
        ]).astype(np.float32)

    def success(self, s):
        return bool(s["chops"] >= self.required and s["grasped"])

    def failed(self, s):
        return bool(self.dropped)

    def reward(self, s):
        if self.dropped:
            return -2.0
        if self.success(s):
            r = self.success_reward
        else:
            r = 1.0 - np.tanh(4.0 * s["reach_dist"])
            if s["grasped"]:
                r = max(r, 1.5 + min(max(s["lift"], 0.0), LIFT_FULL) / LIFT_FULL)
                if self.was_lifted:
                    r = max(r, 2.5 + 1.0 - np.tanh(5.0 * s["aim_dist"]))
                r += 1.5 * s["chops"]
            if s["chopped_now"]:
                r += 3.0
        if s["board_force"] > HARD_HIT_N:
            r -= 0.5
        r -= self.action_penalty(s["tcp"])
        if self.robot_hits_scenery({self.knife_id}):
            r -= SCENERY_PENALTY
        return float(r)

    def info(self, s):
        return {"chops": int(s["chops"]), "grasped": bool(s["grasped"]),
                "stage_grasp": bool(self.grasped_once), "stage_lift": bool(self.was_lifted),
                "stage_chop": bool(s["chops"] > 0), "stage_all_chops": bool(s["chops"] >= self.required)}
