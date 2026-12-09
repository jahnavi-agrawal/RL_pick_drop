"""Common pieces for learned skills.

A skill is the task part of a KitchenEnv: what the policy observes beyond the
robot state, how its behaviour is scored, and when it has succeeded or failed.
The same skill object is used for training (reset() sets up an episode) and
by the task executor (begin() starts from whatever state the kitchen is in).
Skills never move the robot; only the policy's actions do.
"""

from __future__ import annotations

import numpy as np

from robochef.environments.base_env import ROBOT_BODY_NAMES
from robochef.environments.mechanics import CONTAINERS

GRASP_FORCE = 0.3          # N per finger to count as holding something
LIFTED_HEIGHT = 0.03       # m above the start height before "lifted" latches
LIFT_FULL = 0.05           # m of lift that earns the full lift term
SCENERY_PENALTY = 0.25     # per step the robot touches something it should not
ACTION_PENALTY = 0.01      # times (target lead / max lead)^2


def sample_weighted(choices: dict, rng: np.random.Generator, exclude=()) -> str:
    names = [k for k in choices if k not in exclude]
    if not names:
        raise ValueError(f"nothing left to sample from {list(choices)} after excluding {exclude}")
    w = np.array([float(choices[k]) for k in names])
    return str(names[rng.choice(len(names), p=w / w.sum())])


class Skill:
    OBS_DIM = 0
    EXTRA_ACTION_DIM = 0

    def __init__(self, env, task_cfg: dict):
        self.env = env
        self.cfg = task_cfg
        self.mech = env.mechanics
        m = env.model
        self.robot_ids = {m.body(n).id for n in ROBOT_BODY_NAMES}
        self.left_id = m.body("left_finger").id
        self.right_id = m.body("right_finger").id
        self.table_z = float(env.config["table_height"])
        self.table_low = np.array(env.config["table_region"]["low"], dtype=float)
        self.table_high = np.array(env.config["table_region"]["high"], dtype=float)
        self.goal_tolerance = float(env.config["goal_tolerance"])

    # ---------------------------------------------------------- interface
    def reset(self, rng: np.random.Generator, options: dict) -> None:
        """Set up a training episode (may move objects to start stations)."""
        self.begin(options, rng)

    def begin(self, params: dict, rng: np.random.Generator | None = None) -> None:
        """Start the skill from the current state of the kitchen."""

    def compute(self) -> dict:
        raise NotImplementedError

    def observation(self, s: dict) -> np.ndarray:
        raise NotImplementedError

    def reward(self, s: dict) -> float:
        raise NotImplementedError

    def success(self, s: dict) -> bool:
        raise NotImplementedError

    def failed(self, s: dict) -> bool:
        return False

    def info(self, s: dict) -> dict:
        return {}

    def apply_extra_action(self, extra: np.ndarray) -> None:
        pass

    def target_rotation(self):
        return None  # keep the default (gripper pointing down)

    # ------------------------------------------------------------ helpers
    def finger_forces(self, body_id: int) -> tuple[float, float]:
        env = self.env
        return (env.contact_force({self.left_id}, {body_id}),
                env.contact_force({self.right_id}, {body_id}))

    def holds(self, body_id: int) -> bool:
        left, right = self.finger_forces(body_id)
        return left > GRASP_FORCE and right > GRASP_FORCE

    def touches(self, body_id: int) -> bool:
        left, right = self.finger_forces(body_id)
        return left > 1e-6 or right > 1e-6

    def robot_hits_scenery(self, allowed: set[int]) -> bool:
        """True if the robot touches anything other than the `allowed` body ids."""
        m, d = self.env.model, self.env.data
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in self.robot_ids) != (b2 in self.robot_ids):
                other = b2 if b1 in self.robot_ids else b1
                if other not in allowed:
                    return True
        return False

    def action_penalty(self, tcp: np.ndarray) -> float:
        """Penalty for pushing the target far ahead of the hand (jerky, large motions)."""
        env = self.env
        lead = np.linalg.norm(env._target_pos - tcp) / env.max_target_lead
        return ACTION_PENALTY * float(lead) ** 2

    def container_positions(self, exclude=()) -> list[np.ndarray]:
        return [self.env.body_pos(c) for c in CONTAINERS if c not in exclude]

    def sample_table_xy(self, rng: np.random.Generator, avoid: list[np.ndarray],
                        min_dist: float = 0.08) -> np.ndarray:
        """Uniform point in the table goal patch, at least `min_dist` from every point in `avoid`."""
        xy = None
        for _ in range(100):
            xy = rng.uniform(self.table_low, self.table_high)
            if all(np.linalg.norm(xy - p[:2]) >= min_dist for p in avoid):
                return xy
        return xy  # region too crowded; fall back to the last sample
