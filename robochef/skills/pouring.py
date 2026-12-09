"""Pour the blended frappe from the blender jar into the drinking glass, then
put the jar down.

This skill has one extra action: tilt (rotation about the hand's x axis,
perpendicular to the line between the fingers, 6 degrees per unit, 0..75
degrees). The jar lags the hand by up to ~20 degrees in the grip; beyond a
75 degree hand tilt it turns between the pads and is dropped on the way back,
so the command is capped there (the jar then reaches ~50-55 degrees,
above the 45 degree pour threshold). Tilting about the finger axis itself would let the jar spin between
the pads, which only resist that with torsional friction. The action is
[dx, dy, dz, dyaw, grip, dtilt]. Whether liquid moves is decided by
mechanics.py: a jar tilted past `pour_tilt_deg` with its mouth over the glass
fills it over `pour_steps`; tilted anywhere else it spills.

Reward per step:
    reach    0..1      TCP approaches the jar handle point
    grasp    1.5       both fingers on the jar
    lift     1.5..2.5  jar raised off the blender
    over     2.5..3.5  jar mouth approaches a point 5 cm above the glass rim
    tilt     3.5..5.5  tilting (and pouring) while the mouth is over the glass
    poured   5.5..6.5  glass filled; jar tilted back upright
    success  8.0       glass filled and the jar released upright on the table or blender
Spilling or tipping the glass ends the episode (-1).
"""

from __future__ import annotations

import numpy as np

from robochef.controllers.ik import down_rotation
from robochef.environments.mechanics import RIM_HEIGHT
from robochef.skills.base import LIFT_FULL, LIFTED_HEIGHT, SCENERY_PENALTY, Skill, sample_weighted

TILT_STEP = np.deg2rad(6.0)
TILT_MAX = np.deg2rad(75.0)
SUCCESS_REWARD = 8.0
FRAPPE = ("coffee", "milk", "ice")


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


class PourSkill(Skill):
    EXTRA_ACTION_DIM = 1
    # Jar pos (3), grasp site - TCP (3), jar up axis (3), mouth (3), glass rim centre (3),
    # mouth - rim (3), commanded tilt fraction (1), poured (1), grasped (1), jar has contents (1).
    OBS_DIM = 22

    def __init__(self, env, task_cfg):
        super().__init__(env, task_cfg)
        m = env.model
        self.jar_id = m.body("blender_jar").id
        self.lid_id = m.body("blender_lid").id
        self.glass_id = m.body("drinking_glass").id
        self.grasp_site = m.site("jar_grasp").id
        self.mouth_site = m.site("jar_mouth").id
        self.glass_starts = task_cfg.get("glass_starts", {"home": 1.0})
        self.pour_tilt = np.deg2rad(env.config["mechanics"]["pour_tilt_deg"])
        self.pour_steps = int(env.config["mechanics"]["pour_steps"])
        self.tilt = 0.0
        self.rest_z = None
        self.was_lifted = self.grasped_once = self.spilled = False

    def reset(self, rng, options):
        start = options.get("glass_start") or sample_weighted(self.glass_starts, rng)
        if start != "home":
            self.mech.place_container("drinking_glass", self.mech.stations[start])
            self.env.settle(30)
        self.mech.set_contents("blender_jar", FRAPPE, blended=True)
        self.begin({}, rng)

    def begin(self, params, rng=None):
        self.tilt = 0.0
        self.rest_z = float(self.env.body_pos("blender_jar")[2])
        self.was_lifted = self.grasped_once = self.spilled = False

    # ------------------------------------------------------------ control
    def apply_extra_action(self, extra):
        if len(extra):
            self.tilt = float(np.clip(self.tilt + TILT_STEP * float(extra[0]), 0.0, TILT_MAX))

    def target_rotation(self):
        # Rotate about the hand's x axis: the pads pinch the jar along hand y,
        # so friction at both pads holds it against this rotation.
        return down_rotation(self.env._target_yaw) @ _rot_x(self.tilt)

    # ------------------------------------------------------------ scoring
    def compute(self):
        env, mech = self.env, self.mech
        tcp, _ = env.tcp_pose()
        jar = env.data.xpos[self.jar_id].copy()
        up = env.data.xmat[self.jar_id].reshape(3, 3)[:, 2].copy()
        site = env.data.site_xpos[self.grasp_site].copy()
        mouth = env.data.site_xpos[self.mouth_site].copy()
        glass = env.data.xpos[self.glass_id].copy()
        rim = glass + np.array([0, 0, RIM_HEIGHT["drinking_glass"]])
        grasped = self.holds(self.jar_id)
        self.grasped_once |= grasped
        lift = float(jar[2] - (self.rest_z if self.rest_z is not None else jar[2]))
        if grasped and lift > LIFTED_HEIGHT:
            self.was_lifted = True
        if any(e.startswith("spilled_blender_jar") for e in mech.events):
            self.spilled = True
        glass_contents = mech.contents["drinking_glass"]
        poured = glass_contents["blended"] and set(FRAPPE) <= glass_contents["ingredients"]
        tilt_actual = float(np.arccos(np.clip(up[2], -1.0, 1.0)))
        jar_down = (not self.touches(self.jar_id) and up[2] > 0.95
                    and (abs(jar[2] - self.table_z) < 0.012
                         or abs(jar[2] - mech.stations["blender_seat"][2]) < 0.012)
                    and np.linalg.norm(jar[:2] - glass[:2]) > 0.07)
        glass_tipped = env.data.xmat[self.glass_id].reshape(3, 3)[2, 2] < 0.5
        return {
            "tcp": tcp, "jar": jar, "up": up, "site": site, "mouth": mouth, "rim": rim,
            "grasped": grasped, "lift": lift, "poured": bool(poured), "tilt_actual": tilt_actual,
            "jar_down": bool(jar_down), "reach_dist": float(np.linalg.norm(site - tcp)),
            "mouth_xy": float(np.linalg.norm(mouth[:2] - rim[:2])),
            "over_dist": float(np.linalg.norm(mouth - (rim + np.array([0, 0, 0.05])))),
            "has_contents": bool(mech.contents["blender_jar"]["ingredients"]),
            "failed": self.spilled or glass_tipped,
        }

    def observation(self, s):
        return np.concatenate([
            s["jar"], s["site"] - s["tcp"], s["up"], s["mouth"], s["rim"], s["mouth"] - s["rim"],
            [self.tilt / TILT_MAX, float(s["poured"]), float(s["grasped"]), float(s["has_contents"])],
        ]).astype(np.float32)

    def success(self, s):
        return bool(s["poured"] and s["jar_down"])

    def failed(self, s):
        return bool(s["failed"])

    def reward(self, s):
        if s["failed"]:
            return -1.0
        if self.success(s):
            r = SUCCESS_REWARD
        else:
            r = 1.0 - np.tanh(4.0 * s["reach_dist"])
            tilt_frac = min(s["tilt_actual"] / self.pour_tilt, 1.0)
            if s["grasped"]:
                r = max(r, 1.5 + min(max(s["lift"], 0.0), LIFT_FULL) / LIFT_FULL)
                if self.was_lifted and not s["poured"]:
                    r = max(r, 2.5 + 1.0 - np.tanh(8.0 * s["over_dist"]))
                    if s["mouth_xy"] < self.mech.cfg["pour_radius"]:
                        r = max(r, 3.5 + tilt_frac + self.mech.pour_progress / self.pour_steps)
            if s["poured"]:
                r = max(r, 5.5 + (1.0 - tilt_frac))
        r -= self.action_penalty(s["tcp"])
        if self.robot_hits_scenery({self.jar_id, self.lid_id}):
            r -= SCENERY_PENALTY
        return float(r)

    def info(self, s):
        return {"poured": bool(s["poured"]), "grasped": bool(s["grasped"]),
                "stage_grasp": bool(self.grasped_once), "stage_lift": bool(self.was_lifted),
                "stage_pour": bool(s["poured"]), "stage_put_down": bool(s["poured"] and s["jar_down"])}
