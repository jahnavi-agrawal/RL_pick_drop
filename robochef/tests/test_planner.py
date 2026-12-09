"""Recipes, command parsing and the task executor's plumbing.

The executor test uses a do-nothing stand-in policy, so it checks that failures
are detected and reported honestly, not that any skill works.
"""

import numpy as np
import pytest

from robochef.environments.kitchen_env import task_names
from robochef.environments.mechanics import BUTTON_JOINTS
from robochef.recipes.coffee_recipes import RECIPES, Check, EnsureOn, Skill, Wait, skills_needed
from robochef.task_planner.command_parser import parse_command
from robochef.task_planner.task_executor import WAIT_CONDITIONS, TaskExecutor


@pytest.mark.parametrize("command, recipe", [
    ("Make me a black coffee.", "black coffee"),
    ("Prepare an iced coffee.", "iced coffee"),
    ("Make me a frappe.", "frappe"),
    ("Chop the vegetables.", "chopped vegetables"),
    ("could you make coffee", "black coffee"),
])
def test_commands_map_to_recipes(command, recipe):
    assert parse_command(command).name == recipe


def test_unknown_command_is_rejected():
    assert parse_command("make me a sandwich") is None


def test_recipes_only_reference_known_tasks_stations_and_conditions():
    from robochef.environments.scene_builder import load_scene_config
    cfg = load_scene_config()
    tasks, stations = set(task_names()), set(cfg["stations"]) | {"table"}
    for recipe in RECIPES.values():
        assert recipe.steps
        for step in recipe.steps:
            assert isinstance(step, (Skill, Wait, EnsureOn, Check))
            if isinstance(step, Skill):
                assert step.task in tasks, step
                if "goal" in step.params:
                    assert step.params["goal"] in stations, step
                if "button" in step.params:
                    assert step.params["button"] in BUTTON_JOINTS, step
            if isinstance(step, Wait):
                assert step.condition in WAIT_CONDITIONS


def test_recipes_contain_no_motion_data():
    # Recipes name skills and goals; joint angles or trajectories must not appear.
    for recipe in RECIPES.values():
        for step in recipe.steps:
            for v in getattr(step, "params", {}).values():
                assert not isinstance(v, (list, tuple, np.ndarray)), step


def test_three_coffee_recipes_exist():
    assert {"black coffee", "iced coffee", "frappe"} <= set(RECIPES)
    assert "blend_done" in [s.condition for s in RECIPES["frappe"].steps if isinstance(s, Wait)]
    assert skills_needed(RECIPES["black coffee"]) == ["pick_place_cup", "button_press"]


class _Idle:
    def __init__(self, dim):
        self.dim = dim

    def act(self, obs):
        a = np.zeros(self.dim, dtype=np.float32)
        a[4] = 1.0
        return a


class _IdleSkills:
    def policy(self, task):
        return _Idle(6 if task == "pour" else 5)

    def missing(self, tasks):
        return []


def test_executor_reports_a_skill_that_does_not_succeed():
    ex = TaskExecutor(_IdleSkills())
    try:
        result = ex.execute(RECIPES["black coffee"])
    finally:
        ex.close()
    assert not result.ok
    kinds = [s.kind for s in result.steps]
    assert kinds[:2] == ["scripted transit", "learned"]
    assert not result.steps[1].ok and "step limit" in result.steps[1].note
    assert result.drinks["coffee_cup"] == "empty"
