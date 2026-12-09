"""Checkpoints: learning-progression stages, a rolling `latest` for resuming,
and loading a saved policy back for evaluation, videos and the task executor.

    models/<run>/run_info.json                     algorithm, task, seed, spaces
    models/<run>/stages/<stage>.zip                initial / early / mid / final
    models/<run>/stages/<stage>_vecnormalize.pkl   observation statistics at that stage
    models/<run>/latest.zip (+ _vecnormalize.pkl)  rolling checkpoint for --resume
    models/<run>/best/best_model.zip               best evaluation (stats: latest)
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Callable

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback

from robochef.paths import MODELS_DIR

ALGORITHMS = {"ppo": PPO, "sac": SAC}
# Fraction of the run at which each learning-progression checkpoint is saved.
STAGES = {"initial": 0.0, "early": 0.10, "mid": 0.50, "final": 1.0}


def save_with_stats(model, base: Path) -> None:
    model.save(str(base))
    norm = model.get_vec_normalize_env()
    if norm is not None:
        norm.save(str(base) + "_vecnormalize.pkl")


class CheckpointsCallback(BaseCallback):
    """Saves stage checkpoints at fixed fractions of the run plus a rolling `latest`.

    `on_stage(name)` is called after each stage is saved (used to record videos)."""

    def __init__(self, run_dir: Path, total_timesteps: int, latest_every: int,
                 on_stage: Callable[[str], None] | None = None):
        super().__init__()
        self.run_dir = run_dir
        self.stage_dir = run_dir / "stages"
        self.latest_every = latest_every
        self.on_stage = on_stage
        self.pending = sorted(((int(frac * total_timesteps), name)
                               for name, frac in STAGES.items() if name != "final"), key=lambda x: x[0])
        self._last_latest = 0

    def _on_training_start(self) -> None:
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        # Stages already saved by an earlier, interrupted session are kept as they are.
        self.pending = [(t, n) for t, n in self.pending if not (self.stage_dir / f"{n}.zip").exists()]
        self._last_latest = self.num_timesteps
        self._save_due_stages()

    def save_stage(self, name: str) -> None:
        save_with_stats(self.model, self.stage_dir / name)
        print(f"[checkpoint] stage '{name}' saved at {self.num_timesteps:,} steps")
        if self.on_stage:
            self.on_stage(name)

    def _save_due_stages(self) -> None:
        while self.pending and self.num_timesteps >= self.pending[0][0]:
            _, name = self.pending.pop(0)
            self.save_stage(name)

    def _on_step(self) -> bool:
        self._save_due_stages()
        if self.num_timesteps - self._last_latest >= self.latest_every:
            save_with_stats(self.model, self.run_dir / "latest")
            self._last_latest = self.num_timesteps
        return True


# ------------------------------------------------------------------ loading
class Policy:
    """A trained policy plus the observation normalisation it was trained with."""

    def __init__(self, model, normalizer=None, info: dict | None = None):
        self.model = model
        self.normalizer = normalizer
        self.info = info or {}

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = self.normalizer.normalize_obs(obs) if self.normalizer is not None else obs
        action, _ = self.model.predict(o, deterministic=True)
        return np.asarray(action, dtype=np.float32)


def run_info(run: str | Path) -> dict:
    run_dir = Path(run) if Path(run).is_absolute() else MODELS_DIR / run
    return json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))


def checkpoint_paths(run: str | Path, which: str = "final") -> tuple[Path, Path]:
    """(model.zip, vecnormalize.pkl) for a stage name, 'best' or 'latest'."""
    run_dir = Path(run) if Path(run).is_absolute() else MODELS_DIR / run
    if which == "best":
        return run_dir / "best" / "best_model.zip", run_dir / "latest_vecnormalize.pkl"
    if which == "latest":
        return run_dir / "latest.zip", run_dir / "latest_vecnormalize.pkl"
    return run_dir / "stages" / f"{which}.zip", run_dir / "stages" / f"{which}_vecnormalize.pkl"


def load_policy(run: str | Path, which: str = "final", device: str = "cpu") -> Policy:
    info = run_info(run)
    model_path, norm_path = checkpoint_paths(run, which)
    if not model_path.exists():
        raise FileNotFoundError(f"No checkpoint '{which}' for run {run}: {model_path}")
    model = ALGORITHMS[info["algo"]].load(str(model_path), device=device)
    normalizer = None
    if norm_path.exists():
        with open(norm_path, "rb") as f:
            normalizer = pickle.load(f)   # VecNormalize without its env: only the statistics
        normalizer.training = False
    return Policy(model, normalizer, info)
