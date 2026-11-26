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
