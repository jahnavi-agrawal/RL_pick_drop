"""Shared kitchen environment with an end-effector action interface.

Control stack (identical for PPO and SAC):

    policy action  [dx, dy, dz, dyaw, grip] in [-1, 1]^5
        -> TCP target pose (clipped to the workspace, gripper kept pointing down)
        -> damped least-squares IK  -> joint targets
        -> Panda position actuators -> MuJoCo physics

The policy never outputs joint angles and nothing here precomputes a
trajectory; IK only tracks the pose the policy asks for.

Task environments subclass KitchenBaseEnv and override the `_task_*` hooks.
The base class itself has zero reward and never terminates.
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from robochef.controllers.ik import DampedLeastSquaresIK, down_rotation, yaw_of
from robochef.controllers.joint_controller import GRIPPER_MAX_WIDTH, PandaJointController
from robochef.environments.scene_builder import build_kitchen_model, load_scene_config
from robochef.paths import SCENE_CONFIG

ROBOT_BODY_NAMES = ("link0", "link1", "link2", "link3", "link4", "link5", "link6",
                    "link7", "hand", "left_finger", "right_finger")
FINGER_BODY_NAMES = ("left_finger", "right_finger")


class KitchenBaseEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    # Robot part of the observation:
    # tcp xyz (3), sin/cos yaw (2), tcp linear velocity (3),
    # finger width normalised (1), gripper command (1).
    ROBOT_OBS_DIM = 10
    # Extra action dimensions appended after the 5 standard ones (pouring adds a tilt).
    EXTRA_ACTION_DIM = 0

    def __init__(self, config_path: str | Path = SCENE_CONFIG, render_mode: str | None = None,
                 max_episode_steps: int = 200, camera: str = "overview",
                 render_size: tuple[int, int] = (480, 640)):
        super().__init__()
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"Unsupported render_mode: {render_mode}")
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.camera = camera
        self.render_size = render_size

        self.config = load_scene_config(config_path)
        self.model, _ = build_kitchen_model(self.config)
        self.data = mujoco.MjData(self.model)

        robot_cfg, ctrl_cfg = self.config["robot"], self.config["control"]
        self.home_qpos = np.array(robot_cfg["home_qpos"], dtype=float)
        self.frame_skip = int(ctrl_cfg["frame_skip"])
        self.settle_steps = int(ctrl_cfg["settle_steps"])
        self.position_step = float(ctrl_cfg["position_step"])
        self.yaw_step = np.deg2rad(float(ctrl_cfg["yaw_step_deg"]))
        self.yaw_limit = np.deg2rad(float(ctrl_cfg["yaw_limit_deg"]))
        self.max_target_lead = float(ctrl_cfg["max_target_lead"])
        self.ik_iterations = int(ctrl_cfg["ik_iterations"])
        self.workspace_low = np.array(ctrl_cfg["workspace"]["low"], dtype=float)
        self.workspace_high = np.array(ctrl_cfg["workspace"]["high"], dtype=float)

        self.ik = DampedLeastSquaresIK(self.model, tcp_offset=robot_cfg["tcp_offset"],
                                       q_rest=self.home_qpos)
        self.controller = PandaJointController(self.model)
        self.robot_body_ids = {self.model.body(n).id for n in ROBOT_BODY_NAMES}
        self.finger_body_ids = {self.model.body(n).id for n in FINGER_BODY_NAMES}

        self._q_cmd = self.home_qpos.copy()
        self._target_pos = np.zeros(3)
        self._target_yaw = 0.0
        self._gripper_cmd = 1.0
        self._prev_tcp = np.zeros(3)
        self._elapsed = 0
        self._viewer = None
        self._renderer = None

        self._setup()
        self.action_space = spaces.Box(-1.0, 1.0, shape=(5 + self.EXTRA_ACTION_DIM,), dtype=np.float32)
        self._reset_simulation()
        self._task_reset()
        obs_dim = self._observation().shape[0]
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

    # ------------------------------------------------------------------ hooks
    def _setup(self) -> None:
        """Called once after the model is built, before the first reset."""

    def _task_reset(self) -> None:
        """Called after the scene is reset and settled."""

    def _task_observation(self) -> np.ndarray:
        return np.zeros(0, dtype=np.float32)

    def _task_reward(self, info: dict) -> float:
        return 0.0

    def _task_terminated(self, info: dict) -> bool:
        return False

    def _task_info(self) -> dict:
        return {}

    def _apply_extra_action(self, extra: np.ndarray) -> None:
        """Handle action dimensions beyond the standard five (none by default)."""

    def _target_rotation(self) -> np.ndarray:
        """Hand rotation the IK should track. Default: pointing down at the target yaw."""
        return down_rotation(self._target_yaw)

    def _after_physics(self) -> None:
        """Called once per action after the physics steps (environment mechanics)."""

    # -------------------------------------------------------------- utilities
    def body_pos(self, name: str) -> np.ndarray:
        return self.data.xpos[self.model.body(name).id].copy()

    def body_rot(self, name: str) -> np.ndarray:
        return self.data.xmat[self.model.body(name).id].reshape(3, 3).copy()

    def site_pos(self, name: str) -> np.ndarray:
        return self.data.site_xpos[self.model.site(name).id].copy()

    def joint_qpos(self, name: str) -> float:
        return float(self.data.qpos[self.model.jnt_qposadr[self.model.joint(name).id]])

    def tcp_pose(self) -> tuple[np.ndarray, float]:
        pos, rot = self.ik.tcp_pose(self.data)
        return pos, yaw_of(rot)

    @property
    def target_pose(self) -> tuple[np.ndarray, float]:
        """Currently commanded TCP target (position, yaw)."""
        return self._target_pos.copy(), self._target_yaw

    def gripper_width(self) -> float:
        return self.controller.gripper_width(self.data)

    def contact_force(self, bodies_a: set[int], bodies_b: set[int]) -> float:
        """Total normal contact force between two sets of body ids (N)."""
        total = 0.0
        wrench = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            if (b1 in bodies_a and b2 in bodies_b) or (b1 in bodies_b and b2 in bodies_a):
                mujoco.mj_contactForce(self.model, self.data, i, wrench)
                total += abs(wrench[0])
        return total

    def finger_forces(self, body_name: str) -> tuple[float, float]:
        """Normal force from each finger on the named body (left, right)."""
        target = {self.model.body(body_name).id}
        return (self.contact_force({self.model.body("left_finger").id}, target),
                self.contact_force({self.model.body("right_finger").id}, target))

    # ---------------------------------------------------------------- core
    def _reset_simulation(self) -> None:
        mujoco.mj_resetData(self.model, self.data)  # objects return to config poses (qpos0)
        self.data.qpos[self.ik.qpos_adr] = self.home_qpos
        for adr in self.controller.finger_qpos_adr:
            self.data.qpos[adr] = GRIPPER_MAX_WIDTH / 2
        self._q_cmd = self.home_qpos.copy()
        self._gripper_cmd = 1.0
        self.controller.set_arm(self.data, self._q_cmd)
        self.controller.set_gripper(self.data, self._gripper_cmd)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(self.settle_steps):
            mujoco.mj_step(self.model, self.data)
        self._target_pos, self._target_yaw = self.tcp_pose()
        self._prev_tcp = self._target_pos.copy()
        self._elapsed = 0

    def _observation(self) -> np.ndarray:
        tcp, yaw = self.tcp_pose()
        vel = (tcp - self._prev_tcp) / (self.frame_skip * self.model.opt.timestep)
        robot = np.concatenate([
            tcp, [np.sin(yaw), np.cos(yaw)], vel,
            [self.gripper_width() / GRIPPER_MAX_WIDTH, self._gripper_cmd],
        ])
        return np.concatenate([robot, self._task_observation()]).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._reset_simulation()
        self._task_reset()
        return self._observation(), self._info(ik_converged=True)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        tcp, _ = self.tcp_pose()
        self._prev_tcp = tcp

        target = self._target_pos + self.position_step * action[:3]
        target = np.clip(target, self.workspace_low, self.workspace_high)
        # Keep the target close to the real TCP so a blocked arm cannot wind up.
        self._target_pos = tcp + np.clip(target - tcp, -self.max_target_lead, self.max_target_lead)
        self._target_yaw = float(np.clip(self._target_yaw + self.yaw_step * action[3],
                                         -self.yaw_limit, self.yaw_limit))
        self._gripper_cmd = float((action[4] + 1.0) / 2.0)
        self._apply_extra_action(action[5:])

        result = self.ik.solve(self._target_pos, self._target_rotation(),
                               q_init=self._q_cmd, max_iterations=self.ik_iterations)
        self._q_cmd = result.q
        self.controller.set_arm(self.data, self._q_cmd)
        self.controller.set_gripper(self.data, self._gripper_cmd)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self._elapsed += 1
        self._after_physics()

        info = self._info(ik_converged=result.converged)
        reward = float(self._task_reward(info))
        terminated = bool(self._task_terminated(info))
        truncated = self._elapsed >= self.max_episode_steps
        if self.render_mode == "human":
            self.render()
        return self._observation(), reward, terminated, truncated, info

    def _info(self, ik_converged: bool) -> dict:
        tcp, yaw = self.tcp_pose()
        info = {
            "tcp_pos": tcp,
            "tcp_yaw": yaw,
            "target_pos": self._target_pos.copy(),
            "gripper_width": self.gripper_width(),
            "ik_converged": ik_converged,
            "elapsed_steps": self._elapsed,
        }
        info.update(self._task_info())
        return info

    # -------------------------------------------------------------- render
    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                h, w = self.render_size
                self._renderer = mujoco.Renderer(self.model, height=h, width=w)
            self._renderer.update_scene(self.data, camera=self.camera)
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer as mj_viewer  # imported lazily: opens a window
                self._viewer = mj_viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
        return None

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
