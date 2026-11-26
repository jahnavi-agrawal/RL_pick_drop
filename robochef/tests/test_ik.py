"""Damped least-squares IK controller."""

import numpy as np
import pytest

from robochef.controllers.ik import down_rotation, rotation_error, yaw_of


@pytest.mark.parametrize("yaw", [-1.2, -0.3, 0.0, 0.7, 1.5])
def test_yaw_round_trip(yaw):
    assert yaw_of(down_rotation(yaw)) == pytest.approx(yaw)


def test_rotation_error_is_zero_for_same_rotation():
    rot = down_rotation(0.4)
    np.testing.assert_allclose(rotation_error(rot, rot), 0.0, atol=1e-9)


def test_rotation_error_matches_known_yaw_difference():
    err = rotation_error(down_rotation(0.3), down_rotation(0.0))
    np.testing.assert_allclose(err, [0.0, 0.0, 0.3], atol=1e-9)


def test_home_pose_matches_config(env):
    env.reset()
    tcp, yaw = env.tcp_pose()
    np.testing.assert_allclose(tcp, [0.40, 0.0, 0.50], atol=0.002)
    assert yaw == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize("target", [
    [0.35, -0.30, 0.25], [0.55, 0.0, 0.30], [0.60, 0.35, 0.40], [0.45, 0.20, 0.20],
])
@pytest.mark.parametrize("yaw", [0.0, 0.8, -0.8])
def test_ik_converges_across_workspace(env, target, yaw):
    res = env.ik.solve(target, down_rotation(yaw), env.home_qpos, max_iterations=300)
    assert res.converged, f"pos err {res.pos_error:.4f}, rot err {res.rot_error:.4f}"
    assert np.all(res.q >= env.ik.q_low) and np.all(res.q <= env.ik.q_high)


def test_ik_does_not_touch_simulation_state(env):
    env.reset()
    qpos = env.data.qpos.copy()
    env.ik.solve([0.5, 0.2, 0.3], down_rotation(0.5), env.home_qpos, max_iterations=100)
    np.testing.assert_array_equal(qpos, env.data.qpos)
