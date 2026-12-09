# RoboChef: a Panda kitchen assistant trained with PPO and SAC

A Franka Panda in MuJoCo learns kitchen manipulation skills (pick-and-place, button pressing, chopping and pouring) with PPO and SAC. A typed command such as "make me an iced coffee" is turned into a recipe and carried out by chaining those learned skills, with the coffee machine, ice dispenser and blender simulated as scripted appliances.

**Status:** all phases are implemented and the test suite passes. No policies have been trained yet, so there are no learned behaviours, reward curves or success rates to report. Training runs on a separate machine by following [instruction.md](instruction.md).

## Repository layout

```text
RL_pick_drop/
├── robochef/            # the kitchen assistant: scene, skills, PPO/SAC training, recipes, dashboard
├── pick_lift/           # earlier standalone project: PPO cube grasp-and-lift (see pick_lift/README.md)
├── mujoco_menagerie/    # git submodule with the Franka Panda model
├── instruction.md       # step-by-step guide for running the training phases
├── .streamlit/          # dashboard theme (dark)
└── requirements.txt
```

Both projects load `mujoco_menagerie/franka_emika_panda/panda.xml` by relative path, so keep the submodule at the repository root.

## Setup

Needs Python 3.11 or 3.12 (MuJoCo 4.1, which the scene was tuned on, needs 3.11+).

```powershell
git clone --recurse-submodules https://github.com/jahnavi-agrawal/RL_pick_drop.git
cd RL_pick_drop
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

If you cloned without `--recurse-submodules`, run `git submodule update --init --recursive`.

Training uses a CUDA GPU if a working one is found and otherwise falls back to the CPU.

## Quick start

From the repository root:

```bash
python -m pytest robochef/tests -q                  # test suite (~20 s)
python robochef/scripts/check_scene.py              # scene validation report
python robochef/experiments/run_plan.py --list      # training plan, time estimates, progress
python robochef/experiments/run_plan.py --phase 2   # train one phase (resumable)
streamlit run robochef/visualization/dashboard.py   # live training dashboard
python robochef/experiments/evaluation.py           # PPO vs SAC evaluation of finished runs
python robochef/scripts/run_command.py "make me an iced coffee" --video robochef/videos/iced.mp4
```

`run_command.py` needs trained skills.

## Documentation

- [robochef/README.md](robochef/README.md): design, control interface, each skill's reward and success test, appliance mechanics, **what is learned and what is scripted**, the PPO vs SAC protocol, and known limitations.
- [instruction.md](instruction.md): how to run the training phase by phase, watch it, and evaluate the results.
- [pick_lift/README.md](pick_lift/README.md): the earlier cube grasp-and-lift project (observation, action and reward definitions, training defaults).
