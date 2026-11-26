"""Damped least-squares inverse kinematics for the Panda tool centre point.

This is the low-level controller under the RL policy: the policy chooses
end-effector motions, and IK converts the resulting TCP target into joint
targets. It reuses the method from pick_lift/ik.py (damped pseudo-inverse,
weighted orientation error, joint-limit clipping) as a reusable class that
runs on its own scratch MjData, so solving never disturbs the simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))

# Gripper pointing straight down, fingers closing along world y at yaw = 0
# (same convention as TARGET_ROT in pick_lift/ik.py).
_DOWN = np.diag([1.0, -1.0, -1.0])


def down_rotation(yaw: float) -> np.ndarray:
    """Rotation of the hand frame for a downward-pointing gripper at `yaw` (rad)."""
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return rz @ _DOWN


def yaw_of(rot: np.ndarray) -> float:
    """Inverse of down_rotation for the yaw component."""
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


def rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """World-frame rotation vector taking `current` to `target`."""
    q_t, q_c, q_c_inv, q_err = (np.empty(4) for _ in range(4))
    mujoco.mju_mat2Quat(q_t, np.ascontiguousarray(target).ravel())
    mujoco.mju_mat2Quat(q_c, np.ascontiguousarray(current).ravel())
    mujoco.mju_negQuat(q_c_inv, q_c)
    mujoco.mju_mulQuat(q_err, q_t, q_c_inv)
    if q_err[0] < 0.0:  # shortest rotation
        q_err = -q_err
    vel = np.empty(3)
    mujoco.mju_quat2Vel(vel, q_err, 1.0)
    return vel


@dataclass
class IKResult:
    q: np.ndarray
    converged: bool
    pos_error: float
    rot_error: float
    iterations: int


class DampedLeastSquaresIK:
    def __init__(
        self,
        model: mujoco.MjModel,
        tcp_offset=(0.0, 0.0, 0.1034),
        ee_body: str = "hand",
        joint_names=ARM_JOINTS,
        damping: float = 0.05,
        orientation_weight: float = 0.5,
        max_joint_step: float = 0.1,
        q_rest: np.ndarray | None = None,
        nullspace_gain: float = 0.05,
    ):
        self.model = model
        self.data = mujoco.MjData(model)  # scratch copy, never stepped
        self.ee_body_id = model.body(ee_body).id
        self.tcp_offset = np.asarray(tcp_offset, dtype=float)
        jids = [model.joint(n).id for n in joint_names]
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in jids])
        self.q_low = np.array([model.jnt_range[j, 0] for j in jids])
        self.q_high = np.array([model.jnt_range[j, 1] for j in jids])
        self.damping = damping
        self.w_rot = orientation_weight
        self.max_joint_step = max_joint_step
        self.q_rest = None if q_rest is None else np.asarray(q_rest, dtype=float)
        self.nullspace_gain = nullspace_gain
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def tcp_pose(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """TCP position and hand rotation from any MjData with up-to-date kinematics."""
        rot = data.xmat[self.ee_body_id].reshape(3, 3)
        pos = data.xpos[self.ee_body_id] + rot @ self.tcp_offset
        return pos.copy(), rot.copy()

    def forward(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.qpos_adr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return self.tcp_pose(self.data)

    def solve(
        self,
        target_pos,
        target_rot,
        q_init,
        max_iterations: int = 100,
        pos_tol: float = 1e-3,
        rot_tol: float = 1e-2,
    ) -> IKResult:
        target_pos = np.asarray(target_pos, dtype=float)
        q = np.clip(np.asarray(q_init, dtype=float).copy(), self.q_low, self.q_high)
        lam2 = self.damping**2
        for it in range(max_iterations):
            pos, rot = self.forward(q)
            e_pos = target_pos - pos
            e_rot = rotation_error(target_rot, rot)
            pos_err, rot_err = float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))
            if pos_err < pos_tol and rot_err < rot_tol:
                return IKResult(q, True, pos_err, rot_err, it)

            mujoco.mj_jac(self.model, self.data, self._jacp, self._jacr, pos, self.ee_body_id)
            jac = np.vstack([self._jacp[:, self.dof_adr], self.w_rot * self._jacr[:, self.dof_adr]])
            err = np.concatenate([e_pos, self.w_rot * e_rot])
            jjt = jac @ jac.T + lam2 * np.eye(6)
            dq = jac.T @ np.linalg.solve(jjt, err)
            if self.q_rest is not None:
                # Secondary task: drift towards the rest posture. The projector
                # uses the exact pseudo-inverse; the damped one leaks into the
                # task space and leaves a ~1 mm steady-state error.
                null = np.eye(len(q)) - np.linalg.pinv(jac) @ jac
                dq += null @ (self.nullspace_gain * (self.q_rest - q))
            largest = np.max(np.abs(dq))
            if largest > self.max_joint_step:
                dq *= self.max_joint_step / largest  # keep the direction
            q = np.clip(q + dq, self.q_low, self.q_high)

        pos, rot = self.forward(q)
        pos_err = float(np.linalg.norm(target_pos - pos))
        rot_err = float(np.linalg.norm(rotation_error(target_rot, rot)))
        return IKResult(q, pos_err < pos_tol and rot_err < rot_tol, pos_err, rot_err, max_iterations)
