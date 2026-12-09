"""Build the kitchen MuJoCo model from kitchen_base.xml plus config/scene.yaml.

Each object lives in its own asset file with its origin at its bottom centre.
The builder attaches those bodies at the poses listed in the config, so object
placement is defined in exactly one place.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import yaml

from robochef.paths import ASSETS_DIR, BASE_SCENE_XML, SCENE_CONFIG


def load_scene_config(path: str | Path = SCENE_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _yaw_quat(yaw_deg: float) -> np.ndarray:
    half = np.deg2rad(yaw_deg) / 2.0
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)])


ROBOT_BODIES = ("link1", "link2", "link3", "link4", "link5", "link6", "link7",
                "hand", "left_finger", "right_finger")


def build_kitchen_spec(config: dict) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(BASE_SCENE_XML))
    # Gravity compensation, as the real Panda controller provides. Without it the
    # position servos sag ~3 mm, enough for one coupled finger to miss a handle.
    for name in ROBOT_BODIES:
        spec.body(name).gravcomp = 1.0
    # Stiffer gripper servo. The Menagerie gripper pushes ~100 N per metre of
    # remaining travel, i.e. only ~1 N on a 2 cm knife handle. Scaling gain and
    # bias together keeps the same ctrl -> opening mapping.
    scale = float(config["robot"].get("gripper_force_scale", 1.0))
    gripper = spec.actuator("actuator8")
    gripper.gainprm[0] *= scale
    gripper.biasprm[1] *= scale
    gripper.biasprm[2] *= scale
    for entry_name, entry in config["objects"].items():
        asset = ASSETS_DIR / entry["file"]
        if not asset.is_file():
            raise FileNotFoundError(f"Asset for '{entry_name}' not found: {asset}")
        # Load a fresh copy per entry so one file can supply several entries.
        child = mujoco.MjSpec.from_file(str(asset))
        frame = spec.worldbody.add_frame(
            pos=list(map(float, entry["pos"])),
            quat=_yaw_quat(float(entry.get("yaw_deg", 0.0))).tolist(),
        )
        for body_name in entry["bodies"]:
            body = child.body(body_name)
            if body is None:
                raise ValueError(f"Body '{body_name}' not found in {asset.name}")
            frame.attach_body(body, "", "")
    # Rigidly join body pairs (e.g. the blender lid to its jar) at their
    # configured relative pose, and stop the joined pair colliding.
    for body1, body2 in config.get("welds", []):
        eq = spec.add_equality()
        eq.type = mujoco.mjtEq.mjEQ_WELD
        eq.objtype = mujoco.mjtObj.mjOBJ_BODY
        eq.name1, eq.name2 = body1, body2
        eq.data[:] = 0.0          # zero quaternion: use the relative pose at qpos0
        eq.data[10] = 1.0         # torque scale
        exclude = spec.add_exclude()
        exclude.bodyname1, exclude.bodyname2 = body1, body2
    return spec


def build_kitchen_model(config: dict | None = None) -> tuple[mujoco.MjModel, dict]:
    """Compile the kitchen. Returns (model, config)."""
    config = config if config is not None else load_scene_config()
    model = build_kitchen_spec(config).compile()
    return model, config
