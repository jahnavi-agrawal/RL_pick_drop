"""Sends joint-space targets to the Panda's position actuators.

The Menagerie Panda uses position-servo actuators for joints 1-7 and one
tendon actuator for the gripper (ctrl 0 = closed, 255 = open).
"""

from __future__ import annotations

import mujoco
import numpy as np

from robochef.controllers.ik import ARM_JOINTS

GRIPPER_MAX_WIDTH = 0.08  # metres between the fingers when fully open


class PandaJointController:
    def __init__(self, model: mujoco.MjModel, joint_names=ARM_JOINTS,
                 gripper_actuator: str = "actuator8"):
        self.model = model
        self.arm_actuator_ids = []
        for name in joint_names:
            jid = model.joint(name).id
            matches = [a for a in range(model.nu)
                       if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                       and model.actuator_trnid[a, 0] == jid]
            if not matches:
                raise ValueError(f"No actuator drives joint '{name}'")
            self.arm_actuator_ids.append(matches[0])
        self.arm_actuator_ids = np.array(self.arm_actuator_ids)
        self.arm_ctrl_low = model.actuator_ctrlrange[self.arm_actuator_ids, 0]
        self.arm_ctrl_high = model.actuator_ctrlrange[self.arm_actuator_ids, 1]

        self.gripper_id = model.actuator(gripper_actuator).id
        self.gripper_low, self.gripper_high = model.actuator_ctrlrange[self.gripper_id]
        self.finger_qpos_adr = [model.jnt_qposadr[model.joint(n).id]
                                for n in ("finger_joint1", "finger_joint2")]

    def set_arm(self, data: mujoco.MjData, q_target: np.ndarray) -> None:
        data.ctrl[self.arm_actuator_ids] = np.clip(q_target, self.arm_ctrl_low, self.arm_ctrl_high)

    def set_gripper(self, data: mujoco.MjData, opening: float) -> None:
        """opening: 0 = fully closed, 1 = fully open."""
        opening = float(np.clip(opening, 0.0, 1.0))
        data.ctrl[self.gripper_id] = self.gripper_low + opening * (self.gripper_high - self.gripper_low)

    def gripper_width(self, data: mujoco.MjData) -> float:
        return float(sum(data.qpos[a] for a in self.finger_qpos_adr))
