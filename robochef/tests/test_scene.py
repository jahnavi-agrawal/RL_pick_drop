"""The kitchen scene: placement, resting stability, collisions, reachability."""

import numpy as np
import pytest

from robochef.environments.scene_checks import (
    check_reach_target, free_bodies, object_bodies, outlet_clearances, penetrations,
    resting_drift, unexpected_contacts,
)


def test_every_configured_object_is_in_the_model(env):
    for body in object_bodies(env):
        assert env.model.body(body) is not None


def test_objects_start_at_configured_positions(env):
    env.reset()
    for name, entry in env.config["objects"].items():
        # The first body of each entry is placed at the entry frame origin
        # (all assets use a bottom-centre origin).
        first = entry["bodies"][0]
        if first in free_bodies(env):
            continue  # free bodies have settled by a fraction of a millimetre
        np.testing.assert_allclose(env.body_pos(first), entry["pos"], atol=1e-6, err_msg=name)


def test_resting_objects_do_not_move(env):
    for body, moved in resting_drift(env, seconds=2.0).items():
        assert moved < 0.002, f"{body} drifted {moved * 1000:.2f} mm"


def test_no_unexpected_contacts_or_penetrations(env):
    env.reset()
    assert unexpected_contacts(env) == []
    assert penetrations(env) == []


@pytest.mark.parametrize("target", [
    "knife_handle", "coffee_cup", "drinking_glass", "blender_jar",
    "power_button", "brew_button", "milk_button", "blender_button", "knife_above_carrot",
    "cup_under_outlet", "glass_under_outlet", "glass_under_ice",
    "jar_to_serve", "serve_spot", "jar_under_outlet", "jar_under_ice",
])
def test_reach_target_is_reachable_without_collision(env, target):
    for result in check_reach_target(env, target, env.config["reach_targets"][target]):
        assert result.converged, f"{target}/{result.pose}: IK error {result.pos_error * 1000:.1f} mm"
        assert not result.collisions, f"{target}/{result.pose}: {result.collisions}"


def test_reach_target_list_covers_config(env):
    tested = set(test_reach_target_is_reachable_without_collision.pytestmark[0].args[1])
    assert tested == set(env.config["reach_targets"])


def test_containers_fit_under_outlets(env):
    for label, gap in outlet_clearances(env).items():
        assert gap > 0.02, f"{label}: only {gap * 1000:.0f} mm"


def test_reset_is_deterministic(env):
    obs_a, _ = env.reset(seed=0)
    qpos_a = env.data.qpos.copy()
    obs_b, _ = env.reset(seed=123)
    np.testing.assert_array_equal(obs_a, obs_b)
    np.testing.assert_array_equal(qpos_a, env.data.qpos)
