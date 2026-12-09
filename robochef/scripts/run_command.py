"""Run a kitchen command with the trained skills.

    python robochef/scripts/run_command.py "make me an iced coffee"
    python robochef/scripts/run_command.py "make me a black coffee" --video videos/black_coffee.mp4
    python robochef/scripts/run_command.py --list

The command picks a recipe (keyword rules), the recipe lists skills, and each
skill is executed by its trained policy. The step log says which parts were
learned and which were scripted (appliance mechanics, transits between skills).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from robochef.recipes.coffee_recipes import RECIPES, skills_needed  # noqa: E402
from robochef.task_planner.command_parser import parse_command  # noqa: E402
from robochef.task_planner.skill_manager import SkillManager  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", help='e.g. "make me an iced coffee"')
    p.add_argument("--video", type=Path, help="save an MP4 of the whole execution")
    p.add_argument("--checkpoint", default="final", help="final (default), best, or a stage name")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--list", action="store_true", help="list recipes and which skills are trained")
    args = p.parse_args()

    skills = SkillManager(checkpoint=args.checkpoint)
    if args.list or not args.command:
        for name, recipe in RECIPES.items():
            needed = skills_needed(recipe)
            missing = skills.missing(needed)
            state = "ready" if not missing else f"missing: {', '.join(missing)}"
            print(f"{name:20s} skills {', '.join(needed):55s} [{state}]")
        return 0

    recipe = parse_command(args.command)
    if recipe is None:
        print(f"Sorry, I don't know how to do that: '{args.command}'. Try: {', '.join(RECIPES)}.")
        return 1
    missing = skills.missing(skills_needed(recipe))
    if missing:
        print(f"Recipe '{recipe.name}' needs trained policies for: {', '.join(missing)}.")
        return 1

    from robochef.task_planner.task_executor import TaskExecutor
    print(f"Command: {args.command!r} -> recipe: {recipe.name}")
    executor = TaskExecutor(skills, render=args.video is not None, seed=args.seed)
    try:
        result = executor.execute(recipe)
        for s in result.steps:
            mark = "ok  " if s.ok else "FAIL"
            note = f"  ({s.note})" if s.note else ""
            print(f"  {mark} [{s.kind:18s}] {s.step} - {s.steps} steps{note}")
        print(f"Result: {'SUCCESS' if result.ok else 'FAILED'} | contents: {result.drinks}")
        if args.video:
            executor.save_video(args.video)
            print(f"Video: {args.video}")
    finally:
        executor.close()
    return 0 if result.ok else 2


if __name__ == "__main__":
    sys.exit(main())
