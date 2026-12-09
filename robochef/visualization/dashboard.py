"""RoboChef dashboard (Streamlit, dark theme).

    streamlit run robochef/visualization/dashboard.py

Live training: the simulation video, algorithm, task, current episode reward
and the reward-over-training graph, refreshed every few seconds.
Learning progression: replay the same episode at each saved checkpoint,
learning curves, and the PPO vs SAC comparison.

The dashboard only reads files that training writes (logs/, videos/), so it
can be opened and closed at any time without affecting training.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from robochef.visualization.algorithm_comparison import comparison_figure, runs_by_algorithm  # noqa: E402
from robochef.visualization.learning_curves import (  # noqa: E402
    COLOURS, STAGE_ORDER, eval_figure, latest_live_run, list_runs, live_status, load_eval,
    load_metrics, reward_figure, run_config, stage_videos)

st.set_page_config(page_title="RoboChef", page_icon="🍳", layout="wide")
st.markdown("<style>div.block-container{padding-top:1.5rem;} [data-testid='stMetricValue']"
            "{font-size:1.6rem;}</style>", unsafe_allow_html=True)

page = st.sidebar.radio("View", ["Live training", "Learning progression"], label_visibility="collapsed")
runs = list_runs(include_quick=True)


def _task_label(task: str) -> str:
    return task.replace("_", " ")


# ------------------------------------------------------------- live page
def live_page() -> None:
    if not runs:
        st.info("No training runs yet. Start one, e.g. `python robochef/experiments/run_plan.py --phase 2`.")
        return
    default = latest_live_run() or runs[-1]
    run = st.sidebar.selectbox("Run", runs, index=runs.index(default) if default in runs else 0)
    st.title("RoboChef")

    @st.fragment(run_every=3)
    def stats_and_graph():
        status = live_status(run) or {}
        cfg = run_config(run)
        algo = status.get("algorithm") or cfg.get("algorithm", "?")
        task = status.get("task") or cfg.get("task", "?")
        reward = status.get("last_episode_reward")
        c1, c2, c3 = st.columns(3)
        c1.metric("Algorithm", algo)
        c2.metric("Task", _task_label(task))
        c3.metric("Current episode reward", "-" if reward is None else f"{reward:.1f}")
        metrics = load_metrics(run)
        if metrics is None:
            st.caption("Waiting for the first finished episode...")
        else:
            st.plotly_chart(reward_figure(metrics, "Reward over training", colour=COLOURS.get(algo, "#4C9AFF")),
                            width="stretch")

    @st.fragment(run_every=30)
    def video():
        vids = stage_videos(run)
        for key in ("latest", *reversed(STAGE_ORDER)):
            if key in vids:
                st.video(str(vids[key]["path"]), autoplay=True, loop=True, muted=True)
                return
        st.caption("No simulation video yet (the first one is recorded when training starts).")

    left, right = st.columns([5, 6])
    with left:
        video()
    with right:
        stats_and_graph()


# ------------------------------------------------------- progression page
def progression_page() -> None:
    st.title("Learning progression")
    with_videos = [r for r in runs if stage_videos(r)]
    if not with_videos:
        st.info("No checkpoint videos yet. They are recorded automatically at the initial, early (10%), "
                "mid (50%) and final stages of each training run.")
    else:
        run = st.selectbox("Run", with_videos, index=len(with_videos) - 1)
        vids = stage_videos(run)
        stages = [s for s in STAGE_ORDER if s in vids]
        stage = st.select_slider("Checkpoint", options=stages, value=stages[-1])
        meta = vids[stage]
        col_v, col_c = st.columns([5, 6])
        with col_v:
            st.video(str(meta["path"]), autoplay=True, loop=True, muted=True)
            if "timesteps" in meta:
                outcome = "succeeded" if meta.get("success") else "did not succeed"
                st.caption(f"{stage} checkpoint after {meta['timesteps']:,} steps: episode reward "
                           f"{meta.get('reward', float('nan')):.1f}, {outcome}. Same episode at every stage.")
        with col_c:
            metrics, ev = load_metrics(run), load_eval(run)
            algo = run_config(run).get("algorithm", "PPO")
            if metrics is not None:
                st.plotly_chart(reward_figure(metrics, colour=COLOURS.get(algo, "#4C9AFF")),
                                width="stretch")
            if ev is not None:
                st.plotly_chart(eval_figure(ev, colour=COLOURS.get(algo, "#4C9AFF")), width="stretch")

    st.subheader("PPO vs SAC")
    tasks = sorted({run_config(r).get("task") for r in runs if run_config(r).get("task")})
    compared = [t for t in tasks if len(runs_by_algorithm(t)) >= 1]
    if not compared:
        st.caption("No evaluation logs yet.")
        return
    task = st.selectbox("Task", compared, index=compared.index("pick_place_cup") if "pick_place_cup" in compared else 0)
    metric = st.radio("Metric", ["success_rate", "mean_reward"], horizontal=True,
                      format_func=lambda m: "Success rate" if m == "success_rate" else "Mean reward")
    st.plotly_chart(comparison_figure(task, metric), width="stretch")
    st.caption("Mean ± standard deviation over seeds, from each run's periodic evaluation. "
               "Only the step range every seed has reached is shown.")


live_page() if page == "Live training" else progression_page()
