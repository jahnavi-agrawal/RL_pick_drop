"""Gymnasium interface of KitchenBaseEnv."""

import numpy as np
from gymnasium.utils.env_checker import check_env

from robochef.environments.base_env import KitchenBaseEnv


def test_passes_gymnasium_env_checker():
    env = KitchenBaseEnv(max_episode_steps=50)
    check_env(env, skip_render_check=True)
    env.close()


def test_spaces(env):
    assert env.action_space.shape == (5,)
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape == (KitchenBaseEnv.ROBOT_OBS_DIM,)
    assert obs.dtype == np.float32


def test_same_actions_give_same_trajectory(env):
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1, 1, size=(30, 5))
    runs = []
    for _ in range(2):
        env.reset()
        runs.append(np.array([env.step(a)[0] for a in actions]))
    np.testing.assert_array_equal(runs[0], runs[1])


def test_actions_move_tcp_in_commanded_direction(env):
    for axis in range(3):
        env.reset()
        start, _ = env.tcp_pose()
        action = np.zeros(5)
        action[axis] = 1.0 if axis != 2 else -1.0  # move down rather than up near the top
        for _ in range(8):
            env.step(action)
        moved = env.tcp_pose()[0] - start
        # 8 full-scale actions command 12 cm; the 3 cm target-lead limit caps the
        # speed, so expect a clear majority of it, along the commanded axis only.
        assert abs(moved[axis]) > 0.06, f"axis {axis} moved only {moved[axis]:.3f} m"
        assert np.sign(moved[axis]) == np.sign(action[axis])
        others = np.delete(moved, axis)
        assert np.all(np.abs(others) < 0.01), f"axis {axis}: off-axis drift {others}"


def test_target_stays_inside_workspace(env):
    env.reset()
    for _ in range(60):
        env.step(np.array([1.0, 1.0, 1.0, 1.0, 1.0]))
    target, yaw = env.target_pose
    assert np.all(target <= env.workspace_high + 1e-9)
    assert abs(yaw) <= env.yaw_limit + 1e-9


def test_out_of_range_actions_are_clipped(env):
    env.reset()
    a, _ = env.reset()
    obs_big = env.step(np.full(5, 50.0))[0]
    env.reset()
    obs_one = env.step(np.ones(5))[0]
    np.testing.assert_allclose(obs_big, obs_one)


def test_truncates_at_max_episode_steps():
    env = KitchenBaseEnv(max_episode_steps=5)
    env.reset()
    flags = [env.step(np.zeros(5))[3] for _ in range(5)]
    assert flags == [False] * 4 + [True]
    env.close()


def test_rgb_render():
    env = KitchenBaseEnv(render_mode="rgb_array", render_size=(96, 128))
    env.reset()
    frame = env.render()
    assert frame.shape == (96, 128, 3) and frame.std() > 1.0
    env.close()
