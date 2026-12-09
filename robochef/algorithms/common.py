"""Shared training pipeline for PPO and SAC.

Both algorithms train on identical KitchenEnv tasks with the same
observation normalisation, evaluation protocol, checkpoints, logs and videos;
only the learner differs. Entry points: ppo/train_ppo.py and sac/train_sac.py.

Device: `--device auto` (default) uses a CUDA GPU if PyTorch finds a working
one and otherwise falls back to the CPU. Simulation always runs on the CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import yaml
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from robochef.environments.kitchen_env import KitchenEnv, task_names
from robochef.monitoring.checkpoint_manager import STAGES, CheckpointsCallback, Policy, save_with_stats
from robochef.monitoring.metrics_logger import (EvalCSVCallback, LiveStatusCallback, MetricsCSVCallback,
                                                write_json_atomic)
from robochef.paths import LOGS_DIR, MODELS_DIR, ROBOCHEF_DIR, VIDEOS_DIR

EXPERIMENT_CONFIG = ROBOCHEF_DIR / "experiments" / "experiment_config.yaml"

HYPERPARAMETERS = {
    "ppo": {
        "learning_rate": 3e-4,
        "n_steps": 1024,          # per environment, per update
        "batch_size": 256,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,       # generalised advantage estimation
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
    },
    "sac": {
        "learning_rate": 3e-4,
        "buffer_size": 500_000,   # experience replay
        "batch_size": 256,
        "gamma": 0.99,
        "tau": 0.005,             # target-network soft update
        "learning_starts": 10_000,
        "train_freq": 1,
        "gradient_steps": -1,     # one gradient step per environment step collected
        "ent_coef": "auto",       # automatic entropy tuning
    },
}
POLICY_KWARGS = {
    "ppo": {"net_arch": {"pi": [256, 256], "vf": [256, 256]}, "log_std_init": -0.5},
    "sac": {"net_arch": [256, 256]},   # actor and twin Q-critics (SB3 SAC uses two critics + targets)
}
ALGO_CLASSES = {"ppo": PPO, "sac": SAC}


# ----------------------------------------------------------------- helpers
def resolve_device(requested: str) -> str:
    """Pick the torch device, falling back to the CPU if no usable GPU is found."""
    if requested == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")  # make sure the GPU actually works
            return "cuda"
        except Exception as exc:  # broken driver, out of memory, ...
            print(f"[device] CUDA was detected but could not be used ({exc}); using CPU.")
    elif requested == "cuda":
        print("[device] --device cuda was requested but no GPU was found; using CPU.")
    return "cpu"


def default_timesteps(task: str, algo: str) -> int:
    cfg = yaml.safe_load(EXPERIMENT_CONFIG.read_text(encoding="utf-8"))
    return int(cfg["timesteps"].get(task, {}).get(algo, 1_000_000))


def run_name_for(algo: str, task: str, seed: int) -> str:
    return f"{algo}_{task}_seed{seed}"


def make_envs(task: str, n_envs: int, seed: int, monitor_dir: Path):
    vec_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    return make_vec_env(KitchenEnv, n_envs=n_envs, seed=seed, vec_env_cls=vec_cls,
                        env_kwargs={"task": task}, monitor_dir=str(monitor_dir),
                        monitor_kwargs={"info_keywords": ("is_success",)})


class VideoCallback(BaseCallback):
    """Records the task's pinned demo episode: at each stage checkpoint, and as a
    rolling preview (videos/<run>/latest.mp4) for the dashboard."""

    def __init__(self, task: str, video_dir: Path, preview_every: int):
        super().__init__()
        self.task = task
        self.video_dir = video_dir
        self.preview_every = preview_every
        self.enabled = True
        self._last_preview = 0

    def record(self, name: str) -> None:
        if not self.enabled:
            return
        try:
            from robochef.monitoring.video_recorder import record_episode
            policy = Policy(self.model, self.model.get_vec_normalize_env())
            result = record_episode(policy, self.task, self.video_dir / f"{name}.mp4")
            meta = self.video_dir / "videos.json"
            data = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
            data[name] = {**result, "timesteps": int(self.num_timesteps)}
            write_json_atomic(meta, data)
        except Exception as exc:  # no OpenGL, missing ffmpeg, ...
            self.enabled = False
            print(f"[video] recording disabled ({type(exc).__name__}: {exc}). Training continues.")

    def _on_training_start(self) -> None:
        self._last_preview = self.num_timesteps

    def _on_step(self) -> bool:
        if self.preview_every and self.num_timesteps - self._last_preview >= self.preview_every:
            self.record("latest")
            self._last_preview = self.num_timesteps
        return True


# --------------------------------------------------------------------- CLI
def parse_args(algo: str, argv=None):
    p = argparse.ArgumentParser(
        description=f"Train {algo.upper()} on a RoboChef task.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--task", default="pick_place_cup", choices=task_names(),
                   help="task from config/scene.yaml")
    p.add_argument("--timesteps", type=int, default=None,
                   help="total environment steps (default: experiments/experiment_config.yaml)")
    p.add_argument("--n-envs", type=int, default=min(4, os.cpu_count() or 1),
                   help="parallel simulator processes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="auto = GPU if a working one is found, otherwise CPU")
    p.add_argument("--torch-threads", type=int, default=1 if algo == "ppo" else 2,
                   help="PyTorch CPU threads; keep low so the simulators get the cores")
    p.add_argument("--run-name", default=None, help="default: <algo>_<task>_seed<seed>")
    p.add_argument("--eval-every", type=int, default=50_000, help="steps between evaluations")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--preview-every", type=int, default=100_000,
                   help="steps between dashboard preview videos (0 = off)")
    p.add_argument("--no-video", action="store_true", help="skip all video recording")
    p.add_argument("--resume", action="store_true",
                   help="continue this run from latest.zip (also to extend --timesteps)")
    p.add_argument("--quick", action="store_true",
                   help="smoke test: a few thousand steps, run name suffixed _quick")
    return p.parse_args(argv)


def main(algo: str, argv=None) -> None:
    args = parse_args(algo, argv)
    if args.timesteps is None:
        args.timesteps = default_timesteps(args.task, algo)
    if args.quick:
        args.timesteps = 10_240 if algo == "ppo" else 3_000
        args.eval_every, args.eval_episodes, args.preview_every = 4_096 if algo == "ppo" else 1_500, 2, 0
    hp = dict(HYPERPARAMETERS[algo])
    if args.quick and algo == "sac":
        hp["learning_starts"] = 500
    run_name = args.run_name or run_name_for(algo, args.task, args.seed) + ("_quick" if args.quick else "")
    run_dir, log_dir, video_dir = MODELS_DIR / run_name, LOGS_DIR / run_name, VIDEOS_DIR / run_name
    for d in (run_dir, log_dir, video_dir):
        d.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(max(1, args.torch_threads))
    device = resolve_device(args.device)
    n_envs = max(1, args.n_envs)
    print(f"[setup] run '{run_name}' | {algo.upper()} | task {args.task} | device {device} | "
          f"{n_envs} env(s) | {args.timesteps:,} steps | seed {args.seed}")

    train_env = make_envs(args.task, n_envs, args.seed, log_dir / "monitor_train")
    eval_env = make_envs(args.task, 1, args.seed + 10_000, log_dir / "monitor_eval")

    latest, latest_norm = run_dir / "latest.zip", run_dir / "latest_vecnormalize.pkl"
    resumed = args.resume and latest.exists() and latest_norm.exists()
    if args.resume and not resumed:
        print(f"[resume] no checkpoint in {run_dir}; starting a fresh run.")
    if resumed:
        train_env = VecNormalize.load(str(latest_norm), train_env)
        train_env.training = True
        model = ALGO_CLASSES[algo].load(str(latest), env=train_env, device=device)
        if algo == "sac" and (run_dir / "replay_buffer.pkl").exists():
            model.load_replay_buffer(str(run_dir / "replay_buffer.pkl"))
        print(f"[resume] continuing from {model.num_timesteps:,} steps")
    else:
        # Observations are normalised for both algorithms. Rewards are scaled
        # only for PPO (its value targets); SAC uses the raw reward.
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=(algo == "ppo"),
                                 gamma=hp["gamma"])
        model = ALGO_CLASSES[algo]("MlpPolicy", train_env, policy_kwargs=POLICY_KWARGS[algo],
                                   seed=args.seed, device=device, verbose=0,
                                   tensorboard_log=str(log_dir / "tensorboard"), **hp)
    eval_env = VecNormalize(eval_env, training=False, norm_obs=True, norm_reward=False)

    remaining = args.timesteps - model.num_timesteps
    if remaining <= 0:
        print("[done] this run already reached --timesteps; nothing to do.")
        return

    env0 = KitchenEnv(task=args.task)
    write_json_atomic(run_dir / "run_info.json", {
        "algo": algo, "task": args.task, "seed": args.seed, "run": run_name,
        "observation_dim": int(env0.observation_space.shape[0]),
        "action_dim": int(env0.action_space.shape[0]),
    })
    env0.close()
    write_json_atomic(log_dir / "config.json", {
        "algorithm": algo.upper(), "task": args.task, "seed": args.seed,
        "total_timesteps": args.timesteps, "n_envs": n_envs, "device": device,
        "torch_threads": args.torch_threads, "hyperparameters": hp,
        "policy_kwargs": POLICY_KWARGS[algo], "stages": STAGES,
        "observation_normalisation": True, "reward_normalisation": algo == "ppo",
        "torch_version": torch.__version__,
    })

    prev = {}
    if resumed and (log_dir / "summary.json").exists():
        prev = json.loads((log_dir / "summary.json").read_text(encoding="utf-8"))
    wall_offset = float(prev.get("wall_time_total_s", 0.0))

    start = time.time()
    video_cb = VideoCallback(args.task, video_dir, 0 if args.no_video else args.preview_every)
    if args.no_video:
        video_cb.enabled = False
    live = LiveStatusCallback(log_dir / "live_status.json", run_name, algo, args.task, args.timesteps)
    eval_cb = EvalCallback(eval_env, n_eval_episodes=args.eval_episodes,
                           eval_freq=max(args.eval_every // n_envs, 1),
                           best_model_save_path=str(run_dir / "best"),
                           log_path=str(log_dir / "evaluations"), deterministic=True,
                           callback_after_eval=EvalCSVCallback(log_dir / "eval.csv"), verbose=0)
    checkpoints = CheckpointsCallback(run_dir, args.timesteps, latest_every=max(args.eval_every, 25_000),
                                      on_stage=video_cb.record)
    callbacks = [checkpoints, MetricsCSVCallback(log_dir / "metrics.csv", start, wall_offset),
                 live, video_cb, eval_cb]

    steps_at_start = model.num_timesteps
    interrupted = False
    try:
        model.learn(total_timesteps=remaining, callback=callbacks, progress_bar=True,
                    reset_num_timesteps=not resumed, tb_log_name=run_name)
    except KeyboardInterrupt:
        interrupted = True
        print("\n[stop] interrupted; saving a checkpoint so you can --resume.")
    finally:
        save_with_stats(model, run_dir / "latest")
        if algo == "sac":
            model.save_replay_buffer(str(run_dir / "replay_buffer.pkl"))

    elapsed = time.time() - start
    finished = not interrupted and model.num_timesteps >= args.timesteps
    if finished:
        checkpoints.save_stage("final")
    live.flush("finished" if finished else "stopped")
    summary = {
        "run": run_name, "algorithm": algo.upper(), "task": args.task, "seed": args.seed,
        "device": device, "timesteps_done": int(model.num_timesteps),
        "total_timesteps": args.timesteps, "finished": finished,
        "wall_time_total_s": round(wall_offset + elapsed, 1),
        "steps_per_second": round((model.num_timesteps - steps_at_start) / max(elapsed, 1e-6), 1),
        "best_eval_mean_reward": float(eval_cb.best_mean_reward),
        "last_eval_mean_reward": float(eval_cb.last_mean_reward),
    }
    write_json_atomic(log_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    train_env.close()
    eval_env.close()
