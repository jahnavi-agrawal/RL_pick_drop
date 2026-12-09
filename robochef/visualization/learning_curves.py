"""Read training logs and draw reward / success curves (Plotly for the
dashboard, Matplotlib PNGs for reports). Only logged data is plotted."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from robochef.paths import LOGS_DIR, VIDEOS_DIR

STAGE_ORDER = ["initial", "early", "mid", "final"]
COLOURS = {"PPO": "#4C9AFF", "SAC": "#FF8B3D"}


def list_runs(include_quick: bool = False) -> list[str]:
    if not LOGS_DIR.exists():
        return []
    runs = [d.name for d in LOGS_DIR.iterdir() if (d / "config.json").exists()]
    if not include_quick:
        runs = [r for r in runs if not r.endswith("_quick")]
    return sorted(runs)


def run_config(run: str) -> dict:
    path = LOGS_DIR / run / "config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return None
    return df if len(df) else None


def load_metrics(run: str) -> pd.DataFrame | None:
    return _read_csv(LOGS_DIR / run / "metrics.csv")


def load_eval(run: str) -> pd.DataFrame | None:
    return _read_csv(LOGS_DIR / run / "eval.csv")


def live_status(run: str) -> dict | None:
    path = LOGS_DIR / run / "live_status.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def latest_live_run() -> str | None:
    best, best_t = None, -1.0
    for run in list_runs(include_quick=True):
        s = live_status(run)
        if s and s.get("updated_at", 0) > best_t:
            best, best_t = run, s["updated_at"]
    return best


def stage_videos(run: str) -> dict[str, dict]:
    """{stage: {"path": ..., reward, success, timesteps}} for recorded stage videos."""
    vdir = VIDEOS_DIR / run
    meta_path = vdir / "videos.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    out = {}
    for stage in STAGE_ORDER + ["latest"]:
        p = vdir / f"{stage}.mp4"
        if p.exists():
            out[stage] = {"path": p, **meta.get(stage, {})}
    return out


# ----------------------------------------------------------------- plotly
def _dark(fig, title: str, ytitle: str):
    fig.update_layout(template="plotly_dark", title=title, xaxis_title="environment steps",
                      yaxis_title=ytitle, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=40, r=20, t=50, b=40), legend=dict(orientation="h", y=-0.2))
    return fig


def reward_figure(df: pd.DataFrame, title: str = "Episode reward during training", window: int = 50,
                  colour: str = "#4C9AFF"):
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=df["timesteps"], y=df["episode_reward"], mode="markers",
                               marker=dict(size=3, color=colour, opacity=0.25), name="episode"))
    w = max(1, min(window, len(df) // 5 or 1))
    fig.add_trace(go.Scatter(x=df["timesteps"], y=df["episode_reward"].rolling(w, min_periods=1).mean(),
                             mode="lines", line=dict(color=colour, width=2.5), name=f"mean of last {w}"))
    return _dark(fig, title, "episode reward")


def eval_figure(df: pd.DataFrame, metric: str = "success_rate", colour: str = "#4C9AFF"):
    import plotly.graph_objects as go
    fig = go.Figure(go.Scatter(x=df["timesteps"], y=df[metric], mode="lines+markers",
                               line=dict(color=colour, width=2.5), name=metric))
    label = "evaluation success rate" if metric == "success_rate" else "evaluation mean reward"
    if metric == "success_rate":
        fig.update_yaxes(range=[-0.02, 1.02], tickformat=".0%")
    return _dark(fig, label.capitalize(), label)


# ------------------------------------------------------------- matplotlib
def save_run_plot(run: str, out_dir: Path) -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics, ev = load_metrics(run), load_eval(run)
    if metrics is None and ev is None:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if metrics is not None:
        w = max(1, min(50, len(metrics) // 5 or 1))
        axes[0].plot(metrics["timesteps"], metrics["episode_reward"], ".", ms=2, alpha=0.2)
        axes[0].plot(metrics["timesteps"], metrics["episode_reward"].rolling(w, min_periods=1).mean(), lw=2)
        axes[0].set(title="Training episode reward", xlabel="environment steps", ylabel="reward")
    if ev is not None:
        axes[1].plot(ev["timesteps"], ev["success_rate"], "o-")
        axes[1].set(title="Evaluation success rate", xlabel="environment steps", ylabel="success", ylim=(-0.02, 1.02))
    fig.suptitle(run)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run}_curves.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
