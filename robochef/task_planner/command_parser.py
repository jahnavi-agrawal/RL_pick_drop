"""Map a typed command to a recipe with simple keyword rules (no language model)."""

from __future__ import annotations

import re

from robochef.recipes.coffee_recipes import RECIPES, Recipe

# Checked in order: the first rule whose keywords all appear wins.
RULES = [
    (("frappe",), "frappe"),
    (("frappuccino",), "frappe"),
    (("iced", "coffee"), "iced coffee"),
    (("ice", "coffee"), "iced coffee"),
    (("cold", "coffee"), "iced coffee"),
    (("black", "coffee"), "black coffee"),
    (("espresso",), "black coffee"),
    (("coffee",), "black coffee"),
    (("chop",), "chopped vegetables"),
    (("cut",), "chopped vegetables"),
    (("slice",), "chopped vegetables"),
    (("vegetable",), "chopped vegetables"),
    (("carrot",), "chopped vegetables"),
]


def parse_command(text: str) -> Recipe | None:
    words = set(re.findall(r"[a-z]+", text.lower()))
    stems = {w.rstrip("s") for w in words} | words
    for keywords, recipe in RULES:
        if all(k in stems for k in keywords):
            return RECIPES[recipe]
    return None
