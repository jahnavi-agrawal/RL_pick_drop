"""Physical interactions through the RL action interface.

The motions come from the scripted test driver, not a learned policy: these
tests only show that the scene and controller make the tasks physically
possible (grasps hold, buttons travel, the knife can be carried to the board).
"""

import numpy as np
import pytest

from robochef.tests.scripted_driver import drive_to, hold, pick_and_lift, press_button

PRESS_THRESHOLD = -0.003  # metres of button travel counted as a press


@pytest.mark.parametrize("site, body", [
    ("cup_grasp", "coffee_cup"),
    ("glass_grasp", "drinking_glass"),
    ("knife_grasp", "knife"),
    ("jar_grasp", "blender_jar"),
])
def test_object_can_be_grasped_and_lifted(env, site, body):
    r = pick_and_lift(env, site, body, lift=0.12)
    assert r["reached_pregrasp"] and r["reached_grasp"]
    left, right = r["finger_forces"]
    assert left > 0.5 and right > 0.5, f"one-sided grasp: {r['finger_forces']}"
    assert r["lifted_by"] > 0.10, f"lifted only {r['lifted_by'] * 100:.1f} cm"
    assert r["upright"] > 0.95


@pytest.mark.parametrize("site, joint", [
    ("power_button_top", "cm_power_button_joint"),
    ("brew_button_top", "cm_brew_button_joint"),
    ("milk_button_top", "cm_milk_button_joint"),
    ("blender_button_top", "blender_button_joint"),
])
def test_button_presses_and_springs_back(env, site, joint):
    r = press_button(env, site, joint)
    assert r["pressed"] < PRESS_THRESHOLD
    assert r["released"] > -0.0015


def test_buttons_are_not_pressed_at_rest(env):
    env.reset()
    for joint in ("cm_power_button_joint", "cm_brew_button_joint", "cm_milk_button_joint",
                  "blender_button_joint"):
        assert env.joint_qpos(joint) > PRESS_THRESHOLD


def test_knife_can_be_carried_above_the_carrot(env):
    pick_and_lift(env, "knife_grasp", "knife", lift=0.12)
    spec = env.config["reach_targets"]["knife_above_carrot"]
    target = env.site_pos("chop_target") + np.array(spec["offset"])
    assert drive_to(env, target + [0, 0, 0.05], grip=0.0, max_steps=200)
    assert drive_to(env, target, grip=0.0, max_steps=100)
    hold(env, grip=0.0, steps=10)
    edge_above_carrot = env.site_pos("knife_edge") - env.site_pos("chop_target")
    assert np.linalg.norm(edge_above_carrot[:2]) < 0.015
    assert 0.015 < edge_above_carrot[2] < 0.045
