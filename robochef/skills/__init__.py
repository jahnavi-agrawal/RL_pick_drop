"""Learned manipulation skills (task definitions for KitchenEnv)."""

from robochef.skills.button_pressing import ButtonPressSkill
from robochef.skills.chopping import ChopSkill
from robochef.skills.pick_place import PickPlaceSkill
from robochef.skills.pouring import PourSkill

SKILLS = {
    "pick_place": PickPlaceSkill,
    "button_press": ButtonPressSkill,
    "chop": ChopSkill,
    "pour": PourSkill,
}
