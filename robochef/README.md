# RoboChef

A simulated kitchen assistant: a Franka Panda in MuJoCo that will learn kitchen manipulation skills with PPO and SAC. This folder is separate from `../pick_lift/`, which is left unchanged.

**Status: Phase 1 (foundation) complete.** The kitchen scene, end-effector control interface, IK controller and validation tests are in place. No policies have been trained yet, so nothing in this folder is learned behaviour so far.

## Layout

```text
robochef/
├── paths.py                    # all file locations
├── config/scene.yaml           # object poses, robot reset pose, control settings, reach targets
├── assets/                     # one MuJoCo XML per object group (origin = bottom centre)
│   ├── kitchen_base.xml        # Panda (from ../mujoco_menagerie), table, cameras, physics options
│   ├── cutting_board.xml  vegetables.xml  knife.xml
│   ├── coffee_machine.xml blender.xml     kitchen_objects.xml (cup, glass, ice dispenser)
├── controllers/
│   ├── ik.py                   # damped least-squares IK (class version of pick_lift/ik.py)
│   └── joint_controller.py     # sends joint / gripper targets to the Panda actuators
├── environments/
│   ├── scene_builder.py        # attaches each asset at its config pose (MjSpec)
│   ├── base_env.py             # KitchenBaseEnv: Gymnasium env with end-effector actions
│   └── scene_checks.py         # stability, collision, reachability, clearance checks
├── scripts/
│   ├── check_scene.py          # prints a validation report
│   └── view_scene.py           # opens the interactive viewer
└── tests/                      # pytest suite (58 tests)
```

## Running

From the repository root, with the `robot_rl` environment active:

```powershell
python robochef/scripts/check_scene.py     # validation report
python robochef/scripts/view_scene.py      # look at the scene (macOS: mjpython)
python -m pytest robochef/tests -q          # full test suite, ~20 s
```

## Control interface

All task environments subclass `KitchenBaseEnv`, so PPO and SAC see exactly the same interface.

| | |
|---|---|
| Action (5, in [-1, 1]) | TCP Δx, Δy, Δz (1.5 cm per unit), Δyaw (6° per unit), gripper opening (−1 closed … +1 open) |
| Control rate | 25 Hz (20 physics steps of 2 ms per action) |
| Pipeline | action → TCP target (clipped to workspace, gripper kept pointing down) → damped least-squares IK → joint position servos |
| Robot observation (10) | TCP xyz, sin/cos yaw, TCP velocity, finger width, gripper command |
| Task observation | added by each task subclass |
| Reset | fixed pose: TCP at (0.40, 0, 0.50), yaw 0, gripper open; objects at config poses |

The policy never outputs joint angles. IK only tracks the pose the policy commands; no trajectories are precomputed. The commanded target may lead the real TCP by at most 3 cm, which bounds how fast the hand moves and stops a blocked arm from building up a large error.

## Scene

Object poses are fixed (no randomisation), so PPO and SAC start from identical conditions. They are all defined in `config/scene.yaml`. The table surface is at z = 0.15 m and the robot base is at the origin.

| Object | Type | Notes |
|---|---|---|
| Cutting board + carrot | static | carrot lies across the knife's cutting direction |
| Knife (in holder) | free | handle raised 6 cm so fingertips clear the table; handle-heavy so it balances in the grip |
| Blender base + button, jar, lid | static / free / free | jar towards the robot, button further out |
| Coffee machine | static | outlet overhang, cup region, power and brew buttons, indicator lights |
| Ice dispenser | static | same overhang design; ice is added by environment logic |
| Coffee cup, drinking glass | free | |
| Serve spot | site | where drinks are delivered |

Buttons are spring-loaded slide joints: pressing one physically pushes it down, and future environments will read its travel.

### Physics adjustments (and why)

| Change | Reason (measured) |
|---|---|
| Gravity compensation on the arm | without it the position servos sag ~3 mm, enough for one of the coupled fingers to miss a 2 cm knife handle |
| Gripper servo 5× stiffer | the Menagerie gripper gives only ~1 N on a 2 cm handle; now ~5 N on the handle and ~8 N on the cup (real Panda: 70 N) |
| Elliptic friction cone, `impratio = 10` | with the default pyramidal cone, a lifted cup slides and tips over |
| Appliance overhangs 42 cm above their trays | the Panda wrist rises ~30 cm above the fingertips, so lower outlets block placing a glass underneath |
| Buttons rest 7 mm above their panels | MuJoCo does not collide static parts with each other, so a panel would block its own button's travel |
| Reset pose moved back from the Menagerie "home" keyframe | the keyframe puts the hand 0.55 m out, touching the ice dispenser |

## What Phase 1 verifies

`check_scene.py` and the tests check that:

- every object starts where the config says, and nothing drifts more than 2 mm after 2 s at rest;
- there are no unintended contacts or penetrations;
- all 13 reach targets (grasp points, buttons, positions under the outlets, above the carrot, serve spot) and their pre-grasp poses are IK-reachable, and the arm does not collide with the scene there;
- through the 5-D action interface, the cup, glass, knife and blender jar can each be grasped by both fingers and lifted ≥ 10 cm upright; all three buttons press and spring back; the knife can be carried to the chopping pose above the carrot;
- the environment is deterministic and passes Gymnasium's environment checker.

The motions in these tests come from a scripted test driver (`tests/scripted_driver.py`). They only show that the tasks are physically possible. They are not a policy, and they won't be used as one.

Throughput: about 330 environment steps per second on one CPU core.

## Learned vs scripted (so far)

| Component | Status |
|---|---|
| Robot motion | nothing learned yet (Phase 2+) |
| IK, joint servos | low-level controller (not learned, by design) |
| Brewing, ice, blending, chopping-split | not implemented yet; will be environment logic |
