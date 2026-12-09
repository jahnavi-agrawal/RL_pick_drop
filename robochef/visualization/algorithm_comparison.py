"""PPO vs SAC on the same task: evaluation curves averaged over seeds.

    python robochef/visualization/algorithm_comparison.py --task pick_place_cup

Each algorithm's evaluation curve (logs/<run>/eval.csv) is interpolated onto
a common step grid and shown as mean +/- std over its seeds, only over the
range every seed has reached. Nothing is extrapolated or invented: with one
seed there is no spread, and with no runs there is no curve.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from robochef.paths import ROBOCHEF_DIR  # noqa: E402
from robochef.visualization.learning_curves import (COLOURS, _dark, list_runs, load_eval,  # noqa: E402
                                                    run_config)

RESULTS_DIR = ROBOCHEF_DIR / "results"


def runs_by_algorithm(task: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for run in list_runs():
        cfg = run_config(run)
        if cfg.get("task") == task and load_eval(run) is not None:
            out.setdefault(cfg["algorithm"], []).append(run)
    return out


def aggregate(runs: list[str], metric: str, points: int = 60):
    """(grid, mean, std, n) over runs, on the step range all runs have covered."""
    curves = [load_eval(r) for r in runs]
    curves = [c for c in curves if c is not None and len(c) >= 1]
    if not curves:
        return None
    end = min(c["timesteps"].max() for c in curves)
    start = max(c["timesteps"].min() for c in curves)
    grid = np.linspace(start, end, points) if end > start else np.array([end])
    ys = np.array([np.interp(grid, c["timesteps"], c[metric]) for c in curves])
    return grid, ys.mean(axis=0), ys.std(axis=0), len(curves)


def comparison_figure(task: str, metric: str = "success_rate"):
    import plotly.graph_objects as go
    fig = go.Figure()
    for algo, runs in sorted(runs_by_algorithm(task).items()):
        agg = aggregate(runs, metric)
        if agg is None:
            continue
        grid, mean, std, n = agg
        c = COLOURS.get(algo, "#AAAAAA")
        fig.add_trace(go.Scatter(x=np.r_[grid, grid[::-1]], y=np.r_[mean + std, (mean - std)[::-1]],
                                 fill="toself", fillcolor=c, opacity=0.18, line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=grid, y=mean, mode="lines", line=dict(color=c, width=2.5),
                                 name=f"{algo} (n={n} seed{'s' if n != 1 else ''})"))
    label = "evaluation success rate" if metric == "success_rate" else "evaluation mean reward"
    if metric == "success_rate":
        fig.update_yaxes(range=[-0.02, 1.02], tickformat=".0%")
    return _dark(fig, f"PPO vs SAC on {task}: {label}", label)


def save_comparison_png(task: str, out_dir: Path = RESULTS_DIR / "plots") -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by_algo = runs_by_algorithm(task)
    if not by_algo:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in ((axes[0], "success_rate", "evaluation success rate"),
                              (axes[1], "mean_reward", "evaluation mean reward")):
        for algo, runs in sorted(by_algo.items()):
            agg = aggregate(runs, metric)
            if agg is None:
                continue
            grid, mean, std, n = agg
            c = COLOURS.get(algo)
            ax.plot(grid, mean, color=c, lw=2, label=f"{algo} (n={n})")
            ax.fill_between(grid, mean - std, mean + std, color=c, alpha=0.2)
        ax.set(xlabel="environment steps", ylabel=label, title=label)
        ax.legend()
    axes[0].set_ylim(-0.02, 1.02)
    fig.suptitle(f"PPO vs SAC: {task} (mean ± std over seeds)")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{task}_ppo_vs_sac.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="pick_place_cup")
    a = p.parse_args()
    out = save_comparison_png(a.task)
    print(out if out else f"No evaluation logs found for task '{a.task}'.")
