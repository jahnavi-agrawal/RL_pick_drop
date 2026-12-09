"""Test-only helper that drives KitchenBaseEnv through its normal action space.

It produces [dx, dy, dz, dyaw, grip] actions with a proportional rule, so it
exercises the same path a policy uses (action -> IK -> actuators -> physics).
It exists to validate the environment and is never used as, or in place of,
a learned policy.
"""

from __future__ import annotations

import numpy as np

from robochef.environments.base_env import KitchenBaseEnv


def drive_to(env: KitchenBaseEnv, pos, yaw: float = 0.0, grip: float = 1.0,
             max_steps: int = 150, tol: float = 0.004) -> bool:
    """Move the TCP to `pos` (gripper opening `grip` in [0, 1]). Returns True if reached."""
    pos = np.asarray(pos, dtype=float)
    for _ in range(max_steps):
        # Steer the commanded target (not the measured TCP) so the target never
        # overshoots while the arm catches up.
        target_pos, target_yaw = env.target_pose
        action = np.zeros(5)
        action[:3] = np.clip((pos - target_pos) / env.position_step, -1.0, 1.0)
        action[3] = np.clip((yaw - target_yaw) / env.yaw_step, -1.0, 1.0)
        action[4] = 2.0 * grip - 1.0
        _, _, _, _, info = env.step(action)
        if np.linalg.norm(pos - info["tcp_pos"]) < tol:
            return True
    return False


def hold(env: KitchenBaseEnv, grip: float, steps: int) -> None:
    """Keep the TCP target still while setting the gripper."""
    action = np.zeros(5)
    action[4] = 2.0 * grip - 1.0
    for _ in range(steps):
        env.step(action)


def pick_and_lift(env: KitchenBaseEnv, site: str, body: str, lift: float = 0.12) -> dict:
    """Open, approach from above, close on `site`, lift. Returns measurements."""
    env.reset()
    grasp = env.site_pos(site)
    start_z = env.body_pos(body)[2]
    reached_pre = drive_to(env, grasp + [0, 0, 0.10], grip=1.0)
    reached = drive_to(env, grasp, grip=1.0, tol=0.003)
    hold(env, grip=0.0, steps=15)
    forces = env.finger_forces(body)
    drive_to(env, grasp + [0, 0, lift], grip=0.0)
    hold(env, grip=0.0, steps=10)
    return {
        "reached_pregrasp": reached_pre,
        "reached_grasp": reached,
        "finger_forces": forces,
        "lifted_by": float(env.body_pos(body)[2] - start_z),
        "upright": float(env.body_rot(body)[2, 2]),
    }


def press_button(env: KitchenBaseEnv, site: str, joint: str, depth: float = 0.006) -> dict:
    """Close the gripper, descend onto a button, release it. Returns travel measurements."""
    env.reset()
    top = env.site_pos(site)
    # Come in from the robot side at a moderate height: the straight line from
    # home to the coffee-machine buttons sweeps the wrist under the outlet overhang.
    drive_to(env, [0.45, top[1], top[2] + 0.10], grip=0.0)
    drive_to(env, top + [0, 0, 0.06], grip=0.0)
    drive_to(env, top + [0, 0, 0.012], grip=0.0)
    drive_to(env, top + [0, 0, 0.012 - depth - 0.004], grip=0.0, max_steps=25)
    pressed = env.joint_qpos(joint)
    drive_to(env, top + [0, 0, 0.06], grip=0.0)
    hold(env, grip=0.0, steps=10)
    return {"pressed": pressed, "released": env.joint_qpos(joint)}


# ---------------------------------------------------------------------------
# Non-resetting helpers for KitchenEnv skill and mechanics tests.

TRAVEL_Z = 0.42           # TCP height for moving between stations
OVERHANG_X = 0.55         # appliance stations (under an overhang) sit at x ~ 0.62
SLIDE = 0.12              # horizontal approach distance under an overhang


def _travel(env: KitchenBaseEnv, xy, grip: float) -> None:
    """Rise to the travel height, move over `xy`, so carried objects clear the scene."""
    tcp = env.tcp_pose()[0]
    z = max(tcp[2], TRAVEL_Z)
    drive_to(env, [tcp[0], tcp[1], z], grip=grip, max_steps=200)
    drive_to(env, [xy[0], xy[1], z], grip=grip, max_steps=200)


def grasp_and_lift(env: KitchenBaseEnv, site: str, lift: float = 0.10) -> None:
    g = env.site_pos(site)
    if g[0] > OVERHANG_X:
        # Under an overhang: come in low from the robot side, leave the same way.
        front = g - [SLIDE, 0, 0]
        _travel(env, front[:2], grip=1.0)
        drive_to(env, front, grip=1.0, max_steps=200)
        drive_to(env, g, grip=1.0, tol=0.003)
        hold(env, grip=0.0, steps=15)
        drive_to(env, g + [0, 0, 0.01], grip=0.0)
        drive_to(env, front + [0, 0, 0.01], grip=0.0)
        drive_to(env, front + [0, 0, lift], grip=0.0)
        return
    drive_to(env, g + [0, 0, 0.10], grip=1.0)
    drive_to(env, g, grip=1.0, tol=0.003)
    hold(env, grip=0.0, steps=15)
    drive_to(env, g + [0, 0, lift], grip=0.0)


def place_at(env: KitchenBaseEnv, base_target, grasp_offset: float) -> None:
    """Carry the held container so its base lands on `base_target`, release, back away."""
    base_target = np.asarray(base_target, dtype=float)
    under_overhang = base_target[0] > OVERHANG_X
    # Under an overhang, carry the container only 2 cm above the tray: enough to
    # clear the tray edge, low enough that the wrist (which rises ~0.30 m above
    # the fingertips) stays under the overhang even with the tall blender jar.
    above = base_target + [0, 0, grasp_offset + (0.02 if under_overhang else 0.03)]
    entry = above - [SLIDE, 0, 0] if under_overhang else above
    _travel(env, entry[:2], grip=0.0)
    drive_to(env, entry, grip=0.0, max_steps=200)
    drive_to(env, above, grip=0.0)
    drive_to(env, base_target + [0, 0, grasp_offset + 0.004], grip=0.0)
    hold(env, grip=1.0, steps=12)
    if under_overhang:
        # Rise until the fingertips clear the container's rim (the blender lid
        # passes between the open fingers), then back out under the overhang.
        drive_to(env, env.tcp_pose()[0] + [0, 0, 0.03], grip=1.0)
        drive_to(env, env.tcp_pose()[0] - [SLIDE, 0, 0], grip=1.0)
    drive_to(env, env.tcp_pose()[0] + [0, 0, 0.08], grip=1.0)


def press(env: KitchenBaseEnv, site: str, depth: float = 0.006) -> None:
    """Press a button without resetting (closed gripper)."""
    top = env.site_pos(site)
    if top[1] > 0.3:
        # Coffee machine panel: come in from the robot side at moderate height;
        # the straight line from home sweeps the wrist under the outlet overhang.
        drive_to(env, [0.45, top[1], top[2] + 0.10], grip=0.0)
    else:
        drive_to(env, top + [0, 0, 0.10], grip=0.0, max_steps=200)
    drive_to(env, top + [0, 0, 0.06], grip=0.0)
    drive_to(env, top + [0, 0, 0.012], grip=0.0)
    drive_to(env, top + [0, 0, 0.012 - depth - 0.004], grip=0.0, max_steps=25)
    drive_to(env, top + [0, 0, 0.06], grip=0.0)


def idle(env: KitchenBaseEnv, steps: int, grip: float = 1.0):
    info = {}
    for _ in range(steps):
        action = np.zeros(env.action_space.shape)
        action[4] = 2.0 * grip - 1.0
        _, _, _, _, info = env.step(action)
    return info
