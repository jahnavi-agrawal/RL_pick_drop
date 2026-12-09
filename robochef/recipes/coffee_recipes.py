"""Kitchen recipes as task sequences.

A recipe lists *what* to do, never *how* to move: every manipulation step
names a learned skill (and its goal), and every waiting step names an
appliance condition. Robot motion only ever comes from the trained policies.

Step kinds
    Skill(task, params)   run the learned policy for `task` (a task in scene.yaml)
                          until the skill reports success, e.g.
                          Skill("pick_place_cup", {"goal": "coffee_outlet"})
    Wait(condition)       hold still while the appliance mechanics work
                          (brewing, ice, blending); environment logic, not learned
    EnsureOn()            press the power button only if the machine is off
                          (runs the learned button skill)
    Check(container, drink)  the recipe succeeds only if the container holds the drink

Simplifications (documented, not hidden): the coffee machine's milk button
stands in for a milk dispenser; the blender lid is fixed to the jar.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Skill:
    task: str
    params: dict = field(default_factory=dict)
    label: str = ""

    def describe(self) -> str:
        return self.label or f"{self.task} {self.params}"


@dataclass(frozen=True)
class Wait:
    condition: str          # see task_executor.WAIT_CONDITIONS
    timeout_steps: int = 200
    label: str = ""

    def describe(self) -> str:
        return self.label or f"wait for {self.condition}"


@dataclass(frozen=True)
class EnsureOn:
    label: str = "switch the coffee machine on (if off)"

    def describe(self) -> str:
        return self.label


@dataclass(frozen=True)
class Check:
    container: str
    drink: str
    station: str | None = None
    label: str = ""

    def describe(self) -> str:
        where = f" at {self.station}" if self.station else ""
        return self.label or f"check: {self.container} holds {self.drink}{where}"


@dataclass(frozen=True)
class Recipe:
    name: str
    description: str
    steps: tuple


BLACK_COFFEE = Recipe(
    name="black coffee",
    description="Cup under the outlet, brew, serve.",
    steps=(
        Skill("pick_place_cup", {"goal": "coffee_outlet"}, "pick up the cup and place it under the coffee outlet"),
        EnsureOn(),
        Skill("button_press", {"button": "brew"}, "press brew"),
        Wait("coffee_done", label="wait for brewing to finish"),
        Skill("pick_place_cup", {"goal": "serve"}, "serve the coffee"),
        Check("coffee_cup", "black coffee", "serve"),
    ),
)

ICED_COFFEE = Recipe(
    name="iced coffee",
    description="Glass under the ice chute, then under the outlet, brew, serve.",
    steps=(
        Skill("pick_place_glass", {"goal": "ice_dispenser"}, "pick up the glass and place it under the ice chute"),
        Wait("ice_added", label="wait for the ice"),
        Skill("pick_place_glass", {"goal": "coffee_outlet"}, "place the glass under the coffee outlet"),
        EnsureOn(),
        Skill("button_press", {"button": "brew"}, "press brew"),
        Wait("coffee_done", label="wait for brewing to finish"),
        Skill("pick_place_glass", {"goal": "serve"}, "serve the iced coffee"),
        Check("drinking_glass", "iced coffee", "serve"),
    ),
)

FRAPPE = Recipe(
    name="frappe",
    description="Coffee, milk and ice into the blender jar, blend, pour into the glass, serve.",
    steps=(
        Skill("pick_place_jar", {"goal": "coffee_outlet"}, "pick up the blender jar and place it under the outlet"),
        EnsureOn(),
        Skill("button_press", {"button": "brew"}, "add coffee (press brew)"),
        Wait("coffee_done", label="wait for the coffee"),
        Skill("button_press", {"button": "milk"}, "add milk (press milk)"),
        Wait("milk_done", label="wait for the milk"),
        Skill("pick_place_jar", {"goal": "ice_dispenser"}, "move the jar under the ice chute"),
        Wait("ice_added", label="wait for the ice"),
        Skill("pick_place_jar", {"goal": "blender_seat"}, "put the jar back on the blender"),
        Skill("button_press", {"button": "blender"}, "start the blender"),
        Wait("blend_done", label="wait for blending to finish"),
        Skill("pick_place_glass", {"goal": "serve"}, "put the serving glass at the serve spot"),
        Skill("pour", {}, "pour the frappe into the glass and put the jar down"),
        Check("drinking_glass", "frappe", "serve"),
    ),
)

CHOPPED_VEGETABLES = Recipe(
    name="chopped vegetables",
    description="Grasp the knife and chop the carrot.",
    steps=(
        Skill("chop", {"chops": 3}, "grasp the knife and chop the carrot three times"),
    ),
)

RECIPES = {r.name: r for r in (BLACK_COFFEE, ICED_COFFEE, FRAPPE, CHOPPED_VEGETABLES)}


def skills_needed(recipe: Recipe) -> list[str]:
    """Tasks (trained policies) a recipe needs, in first-use order."""
    out = []
    for step in recipe.steps:
        task = step.task if isinstance(step, Skill) else "button_press" if isinstance(step, EnsureOn) else None
        if task and task not in out:
            out.append(task)
    return out
