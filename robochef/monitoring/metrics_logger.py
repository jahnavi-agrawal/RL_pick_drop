"""Lightweight training metrics, written to plain files the dashboard can read.

    logs/<run>/metrics.csv       one row per finished training episode
    logs/<run>/eval.csv          one row per evaluation round
    logs/<run>/live_status.json  current algorithm, task, progress, last episode reward
                                 (rewritten at most every few seconds)

Training never waits on the dashboard: it only appends to files, so closing or
never opening the dashboard has no effect on training.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


def write_json_atomic(path: Path, data: dict) -> None:
    """Write via a temporary file so a reader never sees half a file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class MetricsCSVCallback(BaseCallback):
    """Appends one row per finished training episode."""

    FIELDS = ["timesteps", "episode_reward", "episode_length", "success", "wall_time_s"]

    def __init__(self, path: Path, start_time: float, wall_offset: float = 0.0):
        super().__init__()
        self.path = path
        self.start_time = start_time
        self.wall_offset = wall_offset
        self._file = None
        self._writer = None

    def _on_training_start(self) -> None:
        new = not self.path.exists()
        self._file = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        if new:
            self._writer.writerow(self.FIELDS)

    def _on_step(self) -> bool:
        wrote = False
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep is not None:
                self._writer.writerow([
                    self.num_timesteps, round(float(ep["r"]), 4), int(ep["l"]),
                    int(bool(info.get("is_success", False))),
                    round(self.wall_offset + time.time() - self.start_time, 1)])
                wrote = True
        if wrote:
            self._file.flush()
        return True

    def _on_training_end(self) -> None:
        if self._file:
            self._file.close()


class LiveStatusCallback(BaseCallback):
    """Keeps logs/<run>/live_status.json up to date for the dashboard."""

    def __init__(self, path: Path, run: str, algo: str, task: str, total_timesteps: int,
                 every_s: float = 3.0):
        super().__init__()
        self.path = path
        self.status = {"run": run, "algorithm": algo.upper(), "task": task,
                       "total_timesteps": int(total_timesteps), "timesteps": 0,
                       "last_episode_reward": None, "last_episode_success": None,
                       "episodes": 0, "state": "training", "started_at": time.time()}
        self.every_s = every_s
        self._last = 0.0

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep is not None:
                self.status["last_episode_reward"] = round(float(ep["r"]), 3)
                self.status["last_episode_success"] = bool(info.get("is_success", False))
                self.status["episodes"] += 1
        now = time.time()
        if now - self._last >= self.every_s:
            self.flush()
            self._last = now
        return True

    def flush(self, state: str | None = None) -> None:
        if state:
            self.status["state"] = state
        self.status["timesteps"] = int(self.num_timesteps)
        self.status["updated_at"] = time.time()
        write_json_atomic(self.path, self.status)


class EvalCSVCallback(BaseCallback):
    """Called by EvalCallback after each evaluation; logs reward and success rate."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    def _on_step(self) -> bool:
        parent = self.parent
        successes = parent._is_success_buffer
        rate = float(np.mean(successes)) if successes else 0.0
        new = not self.path.exists()
        with self.path.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["timesteps", "mean_reward", "std_reward", "success_rate"])
            rewards = parent.evaluations_results[-1] if parent.evaluations_results else [parent.last_mean_reward]
            w.writerow([self.num_timesteps, round(float(np.mean(rewards)), 4),
                        round(float(np.std(rewards)), 4), round(rate, 3)])
        print(f"[eval] {self.num_timesteps:>10,} steps | mean reward {parent.last_mean_reward:8.2f}"
              f" | success {rate:.0%}")
        return True
