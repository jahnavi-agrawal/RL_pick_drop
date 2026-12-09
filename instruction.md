# Running the RoboChef training

Thanks for running this! You don't need to change any code: just run the commands below, phase by phase, and send the results back.

- Everything runs on a normal laptop CPU. If the laptop has a working NVIDIA GPU it's used automatically; if not, the scripts fall back to the CPU on their own.
- Every run saves checkpoints as it goes. If anything stops it (Ctrl+C, crash, reboot, flat battery), run **the same command again** and it carries on where it left off. Finished runs are skipped.
- Total training time is roughly **12-14 hours**, mostly unattended, so overnight runs work well. You can stop between phases whenever you like.

---

## 1. One-time setup (about 10 minutes)

Needs **Python 3.11 or 3.12** and **git** (MuJoCo 4.1, which the scene was tuned on, needs 3.11+).

```bash
# Get the code including the robot model (it's a git submodule, so --recurse-submodules matters)
git clone --recurse-submodules https://github.com/jahnavi-agrawal/RL_pick_drop.git
cd RL_pick_drop

# If you cloned it before instead:
#   git pull
#   git submodule update --init
```

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Check that everything works (about 20 seconds, all tests should pass):

```bash
python -m pytest robochef/tests -q
```

Then do two short smoke tests (a few minutes each). They only prove that training runs on your machine and don't learn anything useful:

```bash
python robochef/algorithms/ppo/train_ppo.py --quick
python robochef/algorithms/sac/train_sac.py --quick
```

Each prints a first line like `[setup] run 'ppo_pick_place_cup_seed0_quick' | PPO | ... | device cpu | ...` and ends with a short JSON summary. Delete the `*_quick` folders inside `robochef/models`, `robochef/logs` and `robochef/videos` afterwards if you like.

> Run every command from the repository folder (`RL_pick_drop`) with the virtual environment active.

---

## 2. See the plan

```bash
python robochef/experiments/run_plan.py --list
```

This shows every training run, grouped by phase, with its status and a rough time estimate. Once a run has finished, the estimate uses your laptop's measured speed.

---

## 3. Train, phase by phase

Run the phases **in order**. Each command trains all runs of that phase, one after another.

| Phase | Command | What it trains | Rough time |
|---|---|---|---|
| 2 | `python robochef/experiments/run_plan.py --phase 2` | PPO: pick up the cup and put it down at a goal | ~0.5 h |
| 3 | `python robochef/experiments/run_plan.py --phase 3` | SAC on the same task (for the comparison) | ~2-3 h |
| 4 | `python robochef/experiments/run_plan.py --phase 4` | pressing the coffee-machine and blender buttons | ~0.5 h |
| 5 | `python robochef/experiments/run_plan.py --phase 5` | pick-and-place for the glass and the blender jar | ~1.5 h |
| 6 | `python robochef/experiments/run_plan.py --phase 6` | two more seeds each of PPO and SAC (fair comparison) | ~5-6 h |
| 7 | `python robochef/experiments/run_plan.py --phase 7` | stretch goals: pouring and chopping | ~3 h |

To run everything in one go (e.g. overnight): `python robochef/experiments/run_plan.py --all`.

While a run trains you'll see a progress bar and, every 50,000 steps, a line like
`[eval]    350,000 steps | mean reward   210.43 | success 20%`.
Success often stays at 0% for a good while before rising. That's normal. Whether a skill gets there within its budget is exactly what we're finding out, so please don't worry if some stay low.

**Stopping:** press `Ctrl+C` once and wait a few seconds while it saves. To continue, run the same command again.

**Tips:** keep the laptop plugged in and turn off sleep/hibernate. If it gets very hot or slow, add `--n-envs 2` to the command.

---

## 4. Optional: watch it learn

In a **second** terminal (venv active, repo folder):

```bash
streamlit run robochef/visualization/dashboard.py
```

This opens a page in your browser with the robot's latest video, the algorithm and task, the current episode reward and the reward graph. A **Learning progression** page replays the same episode at the 0%, 10%, 50% and 100% checkpoints. The dashboard only reads files, so opening or closing it never affects training.

---

## 5. After training

Evaluate everything and build the PPO vs SAC comparison (a few minutes):

```bash
python robochef/experiments/evaluation.py
```

Then try the full recipes with the trained skills (each saves a video):

```bash
python robochef/scripts/run_command.py --list
python robochef/scripts/run_command.py "make me a black coffee" --video robochef/videos/black_coffee.mp4
python robochef/scripts/run_command.py "prepare an iced coffee" --video robochef/videos/iced_coffee.mp4
python robochef/scripts/run_command.py "make me a frappe" --video robochef/videos/frappe.mp4
python robochef/scripts/run_command.py "chop the vegetables" --video robochef/videos/chop.mp4
```

These may well fail at some step if a skill didn't learn well enough. That's a useful result too, and the printout says which step failed.

---

## 6. Send the results back

Zip these four folders and send them (a Drive link is fine). Except `results`, they're not in git:

```
robochef/models/
robochef/logs/
robochef/videos/
robochef/results/
```

You can send them after any phase. Partial results are useful too.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `XML Error ... panda.xml` / file not found | the robot submodule is missing: `git submodule update --init` |
| errors about worker processes or pickling (often Windows) | add `--n-envs 1` (slower, but no multiprocessing) |
| `[video] recording disabled (...)` | training still works, only videos are skipped. On Linux without a display, try `export MUJOCO_GL=egl` before training. |
| `device cuda` but it crashes with CUDA errors | run single runs with `--device cpu`, e.g. `python robochef/algorithms/ppo/train_ppo.py --task pick_place_cup --device cpu --resume` |
| warning that PPO is slow on GPU | harmless; PPO's small network is often as fast on the CPU |
| something else | copy the full error and the first lines the script printed, and send them over |

## Single runs (if asked for something specific)

```bash
python robochef/algorithms/ppo/train_ppo.py --task pick_place_cup --seed 0 --resume
python robochef/algorithms/sac/train_sac.py --task pick_place_cup --seed 0 --resume
```

Tasks: `pick_place_cup`, `pick_place_glass`, `pick_place_jar`, `button_press`, `chop`, `pour`. Add `--timesteps N` to set the length. Run again with a larger `--timesteps` and `--resume` to extend a finished run.
