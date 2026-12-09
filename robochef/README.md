# RoboChef

A simulated kitchen assistant: a Franka Panda in MuJoCo that learns kitchen manipulation skills with PPO and SAC, then chains them into recipes from typed commands ("make me an iced coffee"). This folder is separate from `../pick_lift/`, which is left unchanged.

**Status: all phases are implemented and tested (87 tests). No policies have been trained yet.** Training runs on a separate machine (see [`../instruction.md`](../instruction.md)). Until those runs finish there are no learned behaviours, reward curves or success rates to report, and none are claimed here.

## Layout

```text
robochef/
├── paths.py                     # all file locations
├── config/scene.yaml            # object poses, stations, appliance settings, task definitions
├── assets/                      # one MuJoCo XML per object group (origin = bottom centre)
├── controllers/                 # damped least-squares IK, joint/gripper servo commands
├── environments/
│   ├── base_env.py              # KitchenBaseEnv: Gymnasium env with end-effector actions
│   ├── kitchen_env.py           # KitchenEnv: mechanics + one active skill (training and execution)
│   ├── mechanics.py             # coffee machine, ice, blender, pouring, chopping (environment logic)
│   ├── scene_builder.py         # attaches each asset at its config pose; welds the blender lid
│   └── scene_checks.py          # stability, collision, reachability, clearance checks
├── skills/                      # what each policy observes, how it is rewarded, success/failure
│   ├── pick_place.py  button_pressing.py  chopping.py  pouring.py
├── algorithms/
│   ├── common.py                # shared PPO/SAC pipeline (envs, normalisation, eval, checkpoints)
│   ├── ppo/train_ppo.py   sac/train_sac.py
├── monitoring/                  # metrics CSVs, live status, stage checkpoints, videos
├── recipes/coffee_recipes.py    # black coffee, iced coffee, frappe (+ chopped vegetables)
├── task_planner/                # command parser, skill manager, task executor
├── experiments/
│   ├── experiment_config.yaml   # training plan by phase, budgets, evaluation settings
│   ├── run_plan.py              # runs the plan phase by phase (resumable)
│   └── evaluation.py            # evaluates finished runs, PPO vs SAC tables and plots
├── visualization/
│   ├── dashboard.py             # Streamlit: live training + learning progression
│   ├── learning_curves.py  algorithm_comparison.py  replay.py
├── scripts/                     # check_scene.py, view_scene.py, run_command.py
└── tests/                       # pytest suite
```

Training output goes to `robochef/models/`, `robochef/logs/` and `robochef/videos/` (git-ignored). Evaluation results go to `robochef/results/`.

## Running

From the repository root:

```bash
python -m pytest robochef/tests -q                       # tests, ~20 s
python robochef/scripts/check_scene.py                   # scene validation report
python robochef/experiments/run_plan.py --list           # training plan and progress
python robochef/experiments/run_plan.py --phase 2        # train one phase (resumable)
streamlit run robochef/visualization/dashboard.py        # dashboard (read-only)
python robochef/experiments/evaluation.py                # evaluate finished runs
python robochef/scripts/run_command.py "make me an iced coffee" --video videos/iced.mp4
python robochef/visualization/replay.py --run ppo_pick_place_cup_seed0 --stage early
```

Single runs: `python robochef/algorithms/ppo/train_ppo.py --task pick_place_cup --seed 0` (same flags for `sac/train_sac.py`). `--device auto` uses a CUDA GPU if a working one is found and otherwise falls back to the CPU.

## Control interface

| | |
|---|---|
| Action (5, in [-1, 1]) | TCP Δx, Δy, Δz (1.5 cm per unit), Δyaw (6° per unit), gripper opening (−1 closed … +1 open) |
| Pouring only | a 6th action: tilt about the hand's x axis (6° per unit, 0–75°) |
| Control rate | 25 Hz (20 physics steps of 2 ms per action) |
| Pipeline | action → TCP target (clipped to the workspace) → damped least-squares IK → joint position servos |
| Robot observation (10) | TCP xyz, sin/cos yaw, TCP velocity, finger width, gripper command |
| Reset | fixed pose: TCP at (0.40, 0, 0.50), gripper open; objects at their configured poses |

The policy never outputs joint angles and no trajectories are precomputed. IK only tracks the pose the policy asks for.

## Skills (learned)

Each task in `config/scene.yaml` is one policy. Only task parameters vary between episodes (which station an object starts at, which goal, which button). The scene itself is fixed, so PPO and SAC see identical conditions.

| Task | The policy learns to… | Starts / goals | Success | Steps |
|---|---|---|---|---|
| `pick_place_cup`, `_glass`, `_jar` | reach, grasp, lift, carry and set down a container upright | start at home or a station; goal = station (coffee outlet, ice dispenser, serve spot, blender seat) or a table point | released upright within 2.5 cm of the goal, after having been lifted | 150 |
| `button_press` | press the requested button (power, brew, milk, blender) and move clear | half the episodes have a container standing at the coffee outlet | pressed ≥ 3 mm, then hand ≥ 4 cm above it; another button or a tipped container = failure | 100 |
| `chop` | grasp the knife, lift it out of its holder, make 3 chops at different places on the carrot | fixed | 3 valid chops with the knife still held; dropping the knife = failure | 300 |
| `pour` | grasp the full blender jar, tilt it over the glass, put the jar down | glass at the serve spot or its start | glass holds frappe, jar released upright away from the glass; spilling = failure | 250 |

Rewards are staged and dense (reach → grasp → lift → carry/position → task). Each stage pays more than the previous one, and the success state pays the most for as long as it holds. Small penalties apply for large actions and for the robot touching anything other than its target. Details are in each file's docstring under `skills/`. Rewards cannot be collected without doing the task: a container pushed to the goal without being lifted does not count, and chop reward comes only from valid chops, never from tapping or hovering.

Sub-skill milestones (reach, grasp, lift, place / press / chop / pour) are logged per episode, so `evaluation.py` reports them separately as well as the full-skill success rate.

## Environment mechanics (scripted, not learned)

| Appliance | Behaviour |
|---|---|
| Coffee machine | power button toggles on/off. When on, pressing **brew** (or **milk**) with a container at the outlet dispenses for 2 s. Removing the container aborts it. Lights: power, dispensing, done. |
| Ice dispenser | a container standing under the chute for 1 s gets ice |
| Blender | pressing its button with the jar seated (lid on, not empty) blends for 2.4 s |
| Pouring | a container tilted past 45° empties into another container if its mouth is over it, otherwise it spills |
| Chopping | a blade hit counts if the knife is held, the blade is upright and across the carrot, the edge moves down ≥ 4 cm/s at an uncut segment boundary, and the blade was lifted since the last chop. The carrot segments then slide apart at the cut. |

Container contents are shown with a coloured fill (coffee, iced coffee, milk, frappe).

## Learned vs scripted

| Component | How it is done |
|---|---|
| All arm and gripper motion inside a skill | **learned** (PPO or SAC policy) |
| Grasping, lifting, carrying, placing, pressing, chopping, pouring | **learned** |
| IK, joint servos | low-level controller (by design, not learned) |
| Brewing, ice, milk, blending, liquid transfer, carrot splitting | **scripted** environment mechanics (`mechanics.py`) |
| Command → recipe | **scripted** keyword rules (`command_parser.py`) |
| Recipe → sequence of skills | **scripted** recipe lists (`coffee_recipes.py`), no motion data |
| Waiting for an appliance | **scripted**: the robot holds still |
| Moving back to the home pose between skills | **scripted** transit (straight up, then across), because every skill was trained from home. Logged as "scripted transit" in every execution. |
| Test motions in `tests/scripted_driver.py` | **scripted**, test-only. They prove tasks are physically possible and are never used as policies. |

## PPO vs SAC protocol

Both algorithms use the same `KitchenEnv` tasks, observations, actions, rewards, episode lengths, observation normalisation, evaluation episodes and checkpoint schedule (`algorithms/common.py`). The comparison task (`pick_place_cup`) gets the same budget of 1.5 M environment steps for both, with seeds 0, 1 and 2. `evaluation.py` reports, per algorithm, mean ± std over seeds of:

- final success rate on 50 pinned episodes;
- mean return;
- wall-clock training time;
- environment steps until evaluation success first reaches 50 % and 80 %;
- a late-training stability measure (std of the last five evaluation success rates).

PPO scales rewards (VecNormalize) for its value targets, while SAC uses raw rewards. Hyperparameters are in `algorithms/common.py`.

## Scene and physics adjustments

| Change | Reason (measured) |
|---|---|
| Gravity compensation on the arm | without it the position servos sag ~3 mm, enough for one coupled finger to miss the knife handle |
| Gripper servo 5× stiffer | the Menagerie gripper gives only ~1 N on a 2 cm handle |
| Elliptic friction cone, `impratio = 10` | with the default pyramidal cone, a lifted cup slides and tips |
| Appliance overhangs 47 cm above their trays | the Panda wrist rises ~30 cm above the fingertips. At 42 cm, link 6 hit the nozzle when holding the blender jar underneath. |
| Buttons rest 7 mm above their panels | MuJoCo does not collide static parts with each other, so a panel would block its own button |
| Milk button on the coffee machine | the frappe needs milk; reuses the button skill instead of adding another appliance |
| Blender lid welded to the jar | a loose lid falls off when the jar is tilted to pour |
| Carrot built from six 2 cm segments | segment boundaries are the cut positions; the segments slide apart to show cuts |

## Known limitations

- **Nothing is trained yet.** Whether each skill reaches a useful success rate within its budget is unknown until the runs finish. Long-horizon skills (chopping, pouring) are the least likely to succeed within budget.
- **Pouring tilt is capped.** The jar lags the hand by up to ~20° in the grip and is dropped when tilted back from beyond ~75°, so the tilt command is capped at 75° and pouring starts at 45°.
- **Stations under the overhangs are tight.** Containers must enter low and from the robot side (the wrist otherwise hits the overhang). The scripted tests confirm this is possible, but it is a hard exploration problem for RL.
- **Recipes chain separately trained skills.** Each skill was trained from the home pose with the rest of the kitchen in its default state. During a recipe, earlier steps change the kitchen (machine on, containers moved), so a skill can meet states it rarely saw.
- **Resume caveats.** After a crash (not Ctrl+C), SAC resumes without its replay buffer. The `best` checkpoint uses the latest normalisation statistics.
