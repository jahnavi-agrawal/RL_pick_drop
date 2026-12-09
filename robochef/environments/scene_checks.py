"""Scene validation: resting stability, unwanted contacts, reachability, clearance.

Used by scripts/check_scene.py (human-readable report) and by the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from robochef.controllers.ik import down_rotation
from robochef.environments.base_env import KitchenBaseEnv

PENETRATION_TOL = 0.002  # metres


def _root_name(model: mujoco.MjModel, body_id: int) -> str:
    """Name of the top-level scene object (or robot) a body belongs to."""
    while model.body_parentid[body_id] != 0:
        body_id = model.body_parentid[body_id]
    return model.body(body_id).name


def object_bodies(env: KitchenBaseEnv) -> list[str]:
    return [b for entry in env.config["objects"].values() for b in entry["bodies"]]


def free_bodies(env: KitchenBaseEnv) -> list[str]:
    m = env.model
    return [m.body(m.jnt_bodyid[j]).name for j in range(m.njnt)
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]


ROBOT_ROOT = "link0"  # every Panda body hangs under link0


def unexpected_contacts(env: KitchenBaseEnv, ignore=frozenset()) -> list[tuple[str, str, float]]:
    """Contacts between different scene objects (or object and robot) that are not by design.

    Skipped: contacts with the floor/table, contacts within one object (or the
    robot itself), pairs in allowed_resting_contacts, and anything touching a
    body named in `ignore`.
    """
    m, d = env.model, env.data
    allowed = {frozenset(p) for p in env.config.get("allowed_resting_contacts", [])}
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        a = _root_name(m, m.geom_bodyid[c.geom1])
        b = _root_name(m, m.geom_bodyid[c.geom2])
        names = {a, b}
        if a == b or "world" in names:
            continue
        if "kitchen_table" in names and ROBOT_ROOT not in names:
            continue  # objects resting on the table; the robot hitting it still counts
        if names & set(ignore) or frozenset(names) in allowed:
            continue
        out.append((a, b, float(c.dist)))
    return out


def penetrations(env: KitchenBaseEnv, tol: float = PENETRATION_TOL) -> list[tuple[str, str, float]]:
    m, d = env.model, env.data
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist < -tol:
            out.append((m.geom(c.geom1).name or str(c.geom1), m.geom(c.geom2).name or str(c.geom2),
                        float(c.dist)))
    return out


def resting_drift(env: KitchenBaseEnv, seconds: float = 2.0) -> dict[str, float]:
    """Reset, hold the home pose for `seconds`, return how far each free body moved."""
    env.reset()
    start = {b: env.body_pos(b) for b in free_bodies(env)}
    for _ in range(int(seconds / env.model.opt.timestep)):
        mujoco.mj_step(env.model, env.data)
    return {b: float(np.linalg.norm(env.body_pos(b) - p)) for b, p in start.items()}


@dataclass
class ReachResult:
    name: str
    pose: str  # "target" or "pregrasp"
    position: np.ndarray
    converged: bool
    pos_error: float
    rot_error: float
    collisions: list


def _target_position(env: KitchenBaseEnv, spec: dict) -> np.ndarray:
    return env.site_pos(spec["site"]) + np.asarray(spec.get("offset", [0, 0, 0]), dtype=float)


def check_reach_target(env: KitchenBaseEnv, name: str, spec: dict) -> list[ReachResult]:
    """Solve IK from home for the target (and its pre-grasp), then check the arm
    at that configuration for collisions with the scene. The object the robot
    will be holding there is ignored."""
    env.reset()
    target = _target_position(env, spec)
    rot = down_rotation(np.deg2rad(spec.get("yaw_deg", 0.0)))
    poses = []
    if spec.get("pregrasp"):
        poses.append(("pregrasp", target + np.array([0, 0, spec["pregrasp"]])))
    poses.append(("target", target))
    ignore = {spec["holds"]} if spec.get("holds") else set()

    results, q = [], env.home_qpos.copy()
    for label, pos in poses:
        res = env.ik.solve(pos, rot, q_init=q, max_iterations=400, pos_tol=2e-3, rot_tol=2e-2)
        q = res.q
        # Place the arm at the solution (fingers open) and run collision detection.
        env.data.qpos[env.ik.qpos_adr] = res.q
        mujoco.mj_forward(env.model, env.data)
        hits = [(a, b, dist) for a, b, dist in unexpected_contacts(env, ignore=ignore)
                if ROBOT_ROOT in (a, b)]
        results.append(ReachResult(name, label, pos, res.converged, res.pos_error,
                                   res.rot_error, hits))
    return results


def _container_height(env: KitchenBaseEnv, bodies: tuple[str, ...]) -> float:
    """Height from the first body's origin (its base) to the highest collision geom top."""
    m, d = env.model, env.data
    base_z = env.body_pos(bodies[0])[2]
    top = base_z
    for body in bodies:
        bid = m.body(body).id
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != bid or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
                continue
            half = m.geom_size[g, 2] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else m.geom_size[g, 1]
            top = max(top, d.geom_xpos[g][2] + half)
    return float(top - base_z)


CONTAINERS = {"coffee_cup": ("coffee_cup",), "drinking_glass": ("drinking_glass",),
              "blender_jar": ("blender_jar", "blender_lid")}


def outlet_clearances(env: KitchenBaseEnv) -> dict[str, float]:
    """Vertical gap between the top of each container and the outlet above its region."""
    env.reset()
    heights = {name: _container_height(env, bodies) for name, bodies in CONTAINERS.items()}
    gaps = {}
    for outlet, region in (("coffee_outlet", "cup_region"), ("ice_outlet", "ice_region")):
        drop = env.site_pos(outlet)[2] - env.site_pos(region)[2]
        for body, h in heights.items():
            gaps[f"{body} under {outlet}"] = float(drop - h)
    return gaps
