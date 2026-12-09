"""Find and load the trained policy for each skill.

By default the run with the best final evaluation success rate for a task is
used (from logs/<run>/eval.csv). A run can be pinned per task instead.
"""

from __future__ import annotations

import csv

from robochef.monitoring.checkpoint_manager import Policy, load_policy, run_info
from robochef.paths import LOGS_DIR, MODELS_DIR


def _last_success(run: str) -> float:
    path = LOGS_DIR / run / "eval.csv"
    if not path.exists():
        return -1.0
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    return float(rows[-1]["success_rate"]) if rows else -1.0


def available_runs(task: str) -> list[str]:
    runs = []
    if not MODELS_DIR.exists():
        return runs
    for d in MODELS_DIR.iterdir():
        if (d / "run_info.json").exists() and (d / "stages" / "final.zip").exists():
            if run_info(d.name)["task"] == task and not d.name.endswith("_quick"):
                runs.append(d.name)
    return sorted(runs, key=_last_success, reverse=True)


class SkillManager:
    def __init__(self, pinned: dict[str, str] | None = None, checkpoint: str = "final"):
        self.pinned = pinned or {}
        self.checkpoint = checkpoint
        self._cache: dict[str, Policy] = {}

    def run_for(self, task: str) -> str | None:
        if task in self.pinned:
            return self.pinned[task]
        runs = available_runs(task)
        return runs[0] if runs else None

    def missing(self, tasks: list[str]) -> list[str]:
        return [t for t in tasks if self.run_for(t) is None]

    def policy(self, task: str) -> Policy:
        if task not in self._cache:
            run = self.run_for(task)
            if run is None:
                raise FileNotFoundError(
                    f"No trained policy for '{task}'. Train it first, e.g. "
                    f"python robochef/experiments/run_plan.py --list")
            self._cache[task] = load_policy(run, self.checkpoint)
            print(f"[skills] {task}: using {run} ({self.checkpoint})")
        return self._cache[task]
