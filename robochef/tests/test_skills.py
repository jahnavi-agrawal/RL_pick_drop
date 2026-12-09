"""Skills and appliance mechanics, driven by the scripted test driver.

These show that each skill's success condition is physically reachable through
the policy's action interface and that the mechanics react correctly. The
motions are scripted for testing only; they are not policies.
"""

import numpy as np
import pytest

from robochef.environments.kitchen_env import KitchenEnv
from robochef.tests.scripted_driver import drive_to, grasp_and_lift, idle, place_at, press


@pytest.fixture(scope="module")
def envs():
    made = {}

    def get(task):
        if task not in made:
            made[task] = KitchenEnv(task=task, max_episode_steps=10**6)
        return made[task]
    yield get
    for e in made.values():
        e.close()


@pytest.mark.parametrize("task, site, goal, offset", [
    ("pick_place_cup", "cup_grasp", "coffee_outlet", 0.06),
    ("pick_place_cup", "cup_grasp", "serve", 0.06),
    ("pick_place_glass", "glass_grasp", "ice_dispenser", 0.08),
    ("pick_place_jar", "jar_grasp", "coffee_outlet", 0.105),
])
def test_pick_place_success_is_reachable(envs, task, site, goal, offset):
    env = envs(task)
    env.reset(seed=0, options={"start": "home", "goal": goal})
    assert not env.skill_success()
    grasp_and_lift(env, site)
    place_at(env, env.skill.goal, offset)
    info = idle(env, 5)
    assert info["is_success"], info
    assert info["stage_reach"] and info["stage_grasp"] and info["stage_lift"]


def test_pushing_without_lifting_is_not_success(envs):
    env = envs("pick_place_cup")
    env.reset(seed=0, options={"start": "home", "goal": "serve"})
    # Teleporting the cup onto the goal (as if pushed there) is not a placement.
    env.mechanics.place_container("coffee_cup", env.skill.goal)
    assert not idle(env, 3)["is_success"]


def test_ice_then_coffee_makes_iced_coffee(envs):
    env = envs("pick_place_glass")
    env.reset(seed=0, options={"start": "home", "goal": "ice_dispenser"})
    grasp_and_lift(env, "glass_grasp")
    place_at(env, env.mechanics.stations["ice_dispenser"], 0.08)
    idle(env, env.config["mechanics"]["ice_steps"] + 2)
    assert env.mechanics.contents["drinking_glass"]["ingredients"] == {"ice"}
    env.skill.begin({"goal": "coffee_outlet"})
    grasp_and_lift(env, "glass_grasp")
    place_at(env, env.mechanics.stations["coffee_outlet"], 0.08)
    press(env, "power_button_top")
    assert env.mechanics.machine_on
    press(env, "brew_button_top")
    assert env.mechanics.machine_state == "dispensing"
    idle(env, env.config["mechanics"]["brew_steps"] + 2)
    assert env.mechanics.snapshot()["contents"]["drinking_glass"] == "iced coffee"
    assert env.mechanics.machine_state == "done"


def test_brew_without_container_does_nothing(envs):
    env = envs("button_press")
    env.reset(seed=0, options={"button": "brew", "clutter": None})
    env.mechanics.machine_on = True
    press(env, "brew_button_top")
    assert env.mechanics.machine_state == "idle"
    assert "coffee_no_container" in env.mechanics.events or env.mechanics.contents["coffee_cup"]["ingredients"] == set()


@pytest.mark.parametrize("button", ["power", "brew", "milk", "blender"])
def test_button_press_success_is_reachable(envs, button):
    env = envs("button_press")
    env.reset(seed=0, options={"button": button, "clutter": "coffee_cup"})
    site = {"power": "power_button_top", "brew": "brew_button_top", "milk": "milk_button_top",
            "blender": "blender_button_top"}[button]
    press(env, site)
    info = idle(env, 3, grip=0.0)
    assert info["is_success"], info
    assert not env.skill_failed()


def test_chopping_counts_distinct_chops_and_splits_carrot(envs):
    env = envs("chop")
    env.reset(seed=0)
    seg0 = env.model.geom_pos[env.mechanics.seg_gid].copy()
    grasp_and_lift(env, "knife_grasp", lift=0.12)
    edge_offset = env.site_pos("knife_edge") - env.tcp_pose()[0]
    bounds = env.mechanics.carrot_boundaries()
    for b in (2, 0, 4):
        drive_to(env, bounds[b] - edge_offset + [0, 0, 0.04], grip=0.0, max_steps=200)
        drive_to(env, bounds[b] - edge_offset + [0, 0, -0.01], grip=0.0, max_steps=15)
        drive_to(env, bounds[b] - edge_offset + [0, 0, 0.04], grip=0.0)
    info = idle(env, 2, grip=0.0)
    assert info["chops"] == 3, env.mechanics.cuts
    assert info["is_success"]
    assert not np.allclose(env.model.geom_pos[env.mechanics.seg_gid], seg0)
    env.reset(seed=0)
    np.testing.assert_allclose(env.model.geom_pos[env.mechanics.seg_gid], seg0)


def test_chopping_same_place_twice_counts_once(envs):
    env = envs("chop")
    env.reset(seed=0)
    grasp_and_lift(env, "knife_grasp", lift=0.12)
    edge_offset = env.site_pos("knife_edge") - env.tcp_pose()[0]
    b = env.mechanics.carrot_boundaries()[2]
    for _ in range(2):
        drive_to(env, b - edge_offset + [0, 0, 0.04], grip=0.0, max_steps=200)
        drive_to(env, b - edge_offset + [0, 0, -0.01], grip=0.0, max_steps=15)
    drive_to(env, b - edge_offset + [0, 0, 0.04], grip=0.0)
    assert idle(env, 2, grip=0.0)["chops"] == 1


def test_pouring_fills_glass_and_jar_put_down(envs):
    env = envs("pour")
    env.reset(seed=0, options={"glass_start": "serve"})
    grasp_and_lift(env, "jar_grasp", lift=0.12)
    rim = env.body_pos("drinking_glass") + [0, 0, 0.11]
    # The hanging jar's base swings ~10 cm as it tilts, so start well above the rim.
    drive_to(env, rim + [0, 0, 0.13], grip=0.0, max_steps=200)
    tilt = np.zeros(6)
    tilt[5] = 1.0
    for _ in range(12):
        env.step(tilt)
    tilt[5] = 0.0
    for _ in range(env.config["mechanics"]["pour_steps"] + 3):
        env.step(tilt)
    assert env.mechanics.snapshot()["contents"]["drinking_glass"] == "frappe"
    tilt[5] = -1.0
    for _ in range(16):
        env.step(tilt)
    place_at(env, [0.43, 0.06, env.skill.table_z], 0.105)   # away from the glass
    info = idle(env, 3)
    assert info["poured"] and info["is_success"], info


def test_tilting_away_from_glass_spills_and_fails(envs):
    env = envs("pour")
    env.reset(seed=0, options={"glass_start": "serve"})
    grasp_and_lift(env, "jar_grasp", lift=0.12)
    drive_to(env, [0.45, -0.08, 0.42], grip=0.0, max_steps=200)   # nowhere near the glass
    tilt = np.zeros(6)
    tilt[5] = 1.0
    terminated = False
    for _ in range(30):
        _, _, terminated, _, info = env.step(tilt)
        if terminated:
            break
    assert terminated
    assert env.mechanics.contents["blender_jar"]["ingredients"] == set()
