"""Run the RoboChef training plan (experiment_config.yaml) phase by phase.

    python robochef/experiments/run_plan.py --list          # plan, status, time estimates
    python robochef/experiments/run_plan.py --phase 2       # run one phase (or several: --phase 4 5)
    python robochef/experiments/run_plan.py --all           # everything, in order
    python robochef/experiments/run_plan.py --phase 2 --dry-run

Runs execute one after another, each in its own process. Every run resumes
from its last checkpoint and finished runs are skipped, so the same command
can simply be run again after an interruption (Ctrl+C, crash, reboot).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from robochef.paths import LOGS_DIR, MODELS_DIR  # noqa: E402

CONFIG = Path(__file__).with_name("experiment_config.yaml")
SCRIPTS = {"ppo": REPO_ROOT / "robochef/algorithms/ppo/train_ppo.py",
           "sac": REPO_ROOT / "robochef/algorithms/sac/train_sac.py"}


def load_plan() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def expand(plan: dict, phases: list[int]) -> list[dict]:
    runs = []
    for ph in phases:
        spec = plan["phases"][ph]
        for r in spec["runs"]:
            algo = plan["skill_algo"] if r["algo"] == "skill" else r["algo"]
            for seed in r["seeds"]:
                runs.append({"phase": ph, "task": r["task"], "algo": algo, "seed": int(seed),
                             "timesteps": int(plan["timesteps"][r["task"]][algo]),
                             "name": f"{algo}_{r['task']}_seed{seed}"})
    return runs


def status(run: dict) -> tuple[str, int, float | None]:
    """(state, steps done, measured steps/s)."""
    summary = LOGS_DIR / run["name"] / "summary.json"
    live = LOGS_DIR / run["name"] / "live_status.json"
    done, speed = 0, None
    if summary.exists():
        s = json.loads(summary.read_text(encoding="utf-8"))
        done, speed = int(s.get("timesteps_done", 0)), s.get("steps_per_second")
        if s.get("finished") and done >= run["timesteps"]:
            return "finished", done, speed
    if live.exists():
        done = max(done, int(json.loads(live.read_text(encoding="utf-8")).get("timesteps", 0)))
    if (MODELS_DIR / run["name"] / "latest.zip").exists() or done:
        return "partial", done, speed
    return "not started", 0, speed


def estimate_hours(run: dict, plan: dict, done: int, speed: float | None) -> float:
    sps = speed or plan["estimated_steps_per_s"][run["algo"]]
    return max(run["timesteps"] - done, 0) / max(sps, 1) / 3600


def show(plan: dict, runs: list[dict]) -> None:
    total = 0.0
    current = None
    for r in runs:
        if r["phase"] != current:
            current = r["phase"]
            print(f"\nPhase {current}: {plan['phases'][current]['title']}")
        state, done, speed = status(r)
        hours = 0.0 if state == "finished" else estimate_hours(r, plan, done, speed)
        total += hours
        pct = f"{100 * done / r['timesteps']:.0f}%" if done else ""
        print(f"  {r['name']:34s} {r['timesteps']:>10,} steps  {state:12s} {pct:>5s}  ~{hours:.1f} h left")
    print(f"\nEstimated time left for these runs: ~{total:.1f} h (rough; uses measured speed once known)")


def execute(run: dict, n_envs: int | None, dry_run: bool) -> int:
    cmd = [sys.executable, str(SCRIPTS[run["algo"]]), "--task", run["task"], "--seed", str(run["seed"]),
           "--timesteps", str(run["timesteps"]), "--resume"]
    if n_envs:
        cmd += ["--n-envs", str(n_envs)]
    print(f"\n=== Phase {run['phase']}: {run['name']} ===\n$ {' '.join(cmd)}", flush=True)
    if dry_run:
        return 0
    return subprocess.call(cmd, cwd=REPO_ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1"})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", type=int, nargs="+", help="phase number(s) to run")
    p.add_argument("--all", action="store_true", help="run every phase in order")
    p.add_argument("--list", action="store_true", help="show the plan and progress")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    p.add_argument("--n-envs", type=int, help="parallel simulators per run (default: min(4, cores))")
    a = p.parse_args()

    plan = load_plan()
    all_phases = sorted(plan["phases"])
    phases = all_phases if (a.all or a.list and not a.phase) else (a.phase or [])
    unknown = [ph for ph in phases if ph not in plan["phases"]]
    if unknown:
        print(f"Unknown phase(s) {unknown}. Phases: {all_phases}")
        return 1
    runs = expand(plan, phases)
    if a.list or not phases:
        show(plan, expand(plan, all_phases) if not phases else runs)
        return 0

    started = time.time()
    failures = []
    try:
        for r in runs:
            if status(r)[0] == "finished":
                print(f"[skip] {r['name']} already finished")
                continue
            code = execute(r, a.n_envs, a.dry_run)
            if code != 0:
                failures.append(r["name"])
                print(f"[error] {r['name']} exited with code {code}; continuing with the next run.")
    except KeyboardInterrupt:
        print("\n[stop] plan interrupted. Run the same command again to resume.")
        return 130
    print(f"\nDone in {(time.time() - started) / 3600:.1f} h." +
          (f" Failed runs: {', '.join(failures)}" if failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
