# Panda Cube Lift: PPO

A Franka Emika Panda in MuJoCo learns to grasp and lift a cube with PPO, trained on CPU. The robot starts at an IK-derived grasp configuration with the gripper open, so the hand is already around the cube; this is a grasp-and-lift task, not an approach-from-home task.

## Repository layout

```text
RL_pick_drop/
├── pick_lift/                    # cube grasp-and-lift project
│   ├── paths.py                  # all file locations, anchored to this folder
│   ├── ik.py                     # damped least-squares IK; writes data/grasp_q.npy
│   ├── pick_lift_env.py          # Gymnasium environment (observation, action, reward)
│   ├── train_ppo_cpu.py          # PPO training and optional hyperparameter sweep
│   ├── watch_ppo.py              # plays a trained policy in the MuJoCo viewer
│   ├── assets/
│   │   └── panda_pick_place.xml  # scene: table, cube, pick/drop sites
│   ├── data/
│   │   └── grasp_q.npy           # IK grasp joint angles (start pose)
│   ├── runs/                     # models and evaluations (git-ignored)
│   └── logs/                     # monitor CSVs and TensorBoard logs (git-ignored)
├── robochef/                     # next project: kitchen assistant (in progress)
├── mujoco_menagerie/             # git submodule with the Panda model
└── requirements.txt
```

The scene XML includes `mujoco_menagerie/franka_emika_panda/panda.xml` by relative path, so keep the submodule at the repository root.

## Setup

```powershell
git clone --recurse-submodules https://github.com/jahnavi-agrawal/RL_pick_drop.git
cd RL_pick_drop
python -m venv robot_rl
.\robot_rl\Scripts\Activate.ps1          # macOS/Linux: source robot_rl/bin/activate
pip install -r requirements.txt
```

If you cloned without `--recurse-submodules`, run `git submodule update --init --recursive`.

## Running

Scripts resolve their own paths, so they can be launched from any directory.

```powershell
python pick_lift/ik.py             # solve IK, save data/grasp_q.npy, show the scripted grasp
python pick_lift/train_ppo_cpu.py  # train PPO (1,500,000 timesteps by default)
python pick_lift/train_ppo_cpu.py --sweep   # three one-setting-at-a-time PPO trials
python pick_lift/watch_ppo.py      # watch runs/panda_grasp_lift_v1/best/best_model.zip
```

On macOS, launch viewer scripts with `mjpython` instead of `python`. Running `ik.py` overwrites `data/grasp_q.npy`.

## 1. Observation space

A 26-dimensional observation:

$$
\mathbf{s}_t=
\begin{bmatrix}
\mathbf{q}_t &
\dot{\mathbf{q}}_t &
\mathbf{p}^{ee}_t &
\mathbf{p}^{cube}_t &
\mathbf{p}^{target} &
g_t &
f_t^L &
f_t^R
\end{bmatrix}^{T}\in\mathbb{R}^{26}.
$$

| Variable | Dimension | Description |
|---|---:|---|
| $\mathbf{q}_t$ | 7 | Panda arm joint positions (rad) |
| $\dot{\mathbf{q}}_t$ | 7 | Panda arm joint velocities (rad/s) |
| $\mathbf{p}^{ee}_t$ | 3 | `hand` body position in world coordinates (m) |
| $\mathbf{p}^{cube}_t$ | 3 | Cube position in world coordinates (m) |
| $\mathbf{p}^{target}$ | 3 | `drop_spot` site position in world coordinates (m) |
| $g_t$ | 1 | Normalized gripper command; 0 is closed and 1 is open |
| $f_t^L$ | 1 | Estimated left-finger contact force (N) |
| $f_t^R$ | 1 | Estimated right-finger contact force (N) |

Finger forces come from MuJoCo contact forces between the cube and the `left_finger` / `right_finger` bodies. The target position is observed but not used by the reward.

## 2. Action space

An 8-dimensional action clipped to $[-1,1]^8$. The first seven values increment the arm's joint targets:

$$q_{t+1}^{i,\mathrm{target}} = \text{clip}\left(q_t^{i,\mathrm{target}} + 0.035a_t^i, q_{\min}^i, q_{\max}^i\right), \qquad i = 1, \ldots, 7.$$

The eighth value controls the gripper:

$$
u_t^g=
\begin{cases}
255, & a_t^g>0.2 \quad (\text{open}),\\
0, & a_t^g<-0.2 \quad (\text{close}),\\
u_{t-1}^g, & \text{otherwise (keep previous command)}.
\end{cases}
$$

One environment action advances the simulation by five physics steps. Episodes are truncated at 300 actions.

## 3. Reward

Approach-distance shaping is disabled because the episode starts at the grasp pose.

$$
r_t = \begin{cases}
+1, & \text{first finger contact},\\
+2, & \text{both fingers contact the cube},\\
+20\Delta h_t, & \text{cube lifted with bilateral contact},\\
-0.05(\bar F_t-2)^2, & \text{force regulation, bilateral contact},\\
-0.1\max(0,\bar F_t-8)^2, & \text{excessive force, bilateral contact},\\
+0.5, & \text{per step held at least 5 cm high},\\
+25, & \text{success: held for 10 consecutive actions},\\
-10, & \text{cube dropped},\\
0, & \text{otherwise}.
\end{cases}
$$

## Training defaults

| Setting | Default |
|---|---:|
| Total timesteps | 1,500,000 |
| Parallel environments | 1 |
| Device | CPU |
| Learning rate | $3\times10^{-4}$ |
| Rollout steps (`n_steps`) | 1,024 |
| Batch size | 64 |
| PPO epochs | 10 |
| Discount (`gamma`) | 0.99 |
| GAE lambda | 0.95 |
| Entropy coefficient | 0.01 |

Evaluation runs every 5,000 steps over 20 deterministic episodes; checkpoints are saved every 10,000 steps.

## Notes and limitations

- Reward weights and the 2 N / 8 N force values are experimental starting points, not validated optima.
- Force extraction depends on the body names `cube`, `left_finger`, and `right_finger`.
- The cube pose and arm start pose are fixed, so results do not test generalization to other object positions or start configurations.
