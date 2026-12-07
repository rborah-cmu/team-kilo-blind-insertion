"""Independent MuJoCo/SB3 parity checks and fail-closed deployment guards."""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from kilo.config import load_config, REPO_ROOT
from kilo.insertion.deployment import PolicyKinematics, ResidualController, observation_frame
from kilo.insertion.env import PegInsertionEnv
from scripts.real.rl_insert import validate_start, validate_state, validate_command, FeedbackBuffer


@pytest.fixture
def env():
    return PegInsertionEnv(load_config(REPO_ROOT / 'artifacts/insertion_v4/config.yaml'))


def test_kinematics_and_features_match_training(env):
    kin = PolicyKinematics(env.cfg)
    for seed in (1, 8, 42):
        env.reset(seed=seed)
        env.data.qvel[:7] = np.linspace(-.1, .1, 7)
        env._forward()
        tip, rotation, twist, jac = kin.read(env.data.qpos[:7], env.data.qvel[:7])
        sid = env.control_site_id
        np.testing.assert_allclose(tip, env.data.site_xpos[sid], atol=1e-9)
        np.testing.assert_allclose(rotation, env.data.site_xmat[sid].reshape(3, 3), atol=1e-9)
        jp, jr = np.zeros((3, env.model.nv)), np.zeros((3, env.model.nv))
        mujoco.mj_jacSite(env.model, env.data, jp, jr, sid)
        np.testing.assert_allclose(jac, np.vstack((jp[:, :7], jr[:, :7])), atol=1e-9)
        frame = observation_frame(env.data.qpos[:7], env.data.qvel[:7], env.data.qfrc_constraint[:7],
                                  tip, rotation, twist, env.estimate_xy, env.top_z,
                                  env.previous_action, env.target_position, env.reference)
        np.testing.assert_allclose(frame, env._current_frame(), atol=2e-6)


def test_controller_matches_training_history_targets_and_preload(env):
    env.reset(seed=8)
    kin = PolicyKinematics(env.cfg)
    action = np.array([.9, -.7, -1.])
    controller = ResidualController(env.cfg, env.estimate_xy, env.top_z,
                                    env.data.site_xpos[env.control_site_id], lambda _: action)
    for _ in range(40):
        tip, rotation, twist, jac = kin.read(env.data.qpos[:7], env.data.qvel[:7])
        old_correction = controller.correction.copy()
        target, _ = controller.step(env.data.qpos[:7], env.data.qvel[:7], env.data.qfrc_constraint[:7],
                                    tip, rotation, twist, env._estimated_vertical_force())
        np.testing.assert_allclose(controller.history, env.history, atol=2e-6)
        assert np.max(np.abs(controller.correction - old_correction)) <= .000100001
        lead = env.ins['search_z_lead' if controller.reference.phase == 0 else 'insert_z_lead']
        assert target[2] >= tip[2] - lead
        env.step(action)
        np.testing.assert_allclose(target, env.target_position, atol=1e-9)


def test_bad_actor_stops_before_command(env):
    env.reset(seed=1)
    controller = ResidualController(env.cfg, env.estimate_xy, env.top_z,
                                    env.data.site_xpos[env.control_site_id], lambda _: [np.nan, 0, 0])
    kin = PolicyKinematics(env.cfg)
    tip, rotation, twist, _ = kin.read(env.data.qpos[:7], env.data.qvel[:7])
    with pytest.raises(ValueError):
        controller.step(env.data.qpos[:7], env.data.qvel[:7], np.zeros(7), tip, rotation, twist, 0.)


def test_start_requires_calibration_and_training_pose(env):
    good = dict(tau_sign=1, peg_grasp_verified=True, workspace_verified=True, tip_offset_ee=[0, 0, .047625])
    args = [np.array([.5, 0, .053]), np.eye(3), np.zeros(7), [.5, 0], .05, env.cfg]
    validate_start(*args, good)
    with pytest.raises(ValueError):
        validate_start(*args, {})
    args[0] = np.array([.5, 0, .4])
    with pytest.raises(ValueError, match='3 mm'):
        validate_start(*args, good)


def test_stale_faulted_and_nonfinite_feedback_rejected():
    class Errors:
        __slots__ = ('fault',)
        def __init__(self):
            self.fault = False
    state = SimpleNamespace(current_errors=Errors(), is_fresh=True, robot_mode=1,
                            joint_collision=[False] * 7, cartesian_collision=[False] * 6,
                            robot_time=1., q=[0.] * 7, dq=[0.] * 7, tau_ext_hat_filtered=[0.] * 7,
                            O_F_ext_hat_K=[0.] * 6, O_T_EE=np.eye(4).ravel().tolist())
    validate_state(state)
    with pytest.raises(RuntimeError, match='advance'):
        validate_state(state, 1.)
    state.is_fresh = False
    with pytest.raises(RuntimeError):
        validate_state(state)
    state.is_fresh = True
    state.current_errors.fault = True
    with pytest.raises(RuntimeError):
        validate_state(state)
    state.current_errors.fault = False
    state.q[0] = float('nan')
    with pytest.raises(ValueError):
        validate_state(state)


def test_force_and_geometry_stops_apply_even_at_seated_depth(env):
    tip = np.array([.5, 0, .05 - env.ins['success_depth']])
    validate_command(tip, np.eye(3), tip, np.zeros(6), np.array([.5, 0]), .05, env.cfg)
    with pytest.raises(RuntimeError, match='wrench'):
        validate_command(tip, np.eye(3), tip, [21, 0, 0, 0, 0, 0], np.array([.5, 0]), .05, env.cfg)
    with pytest.raises(RuntimeError, match='search region'):
        validate_command(tip, np.eye(3), tip + [.02, 0, 0], np.zeros(6), np.array([.5, 0]), .05, env.cfg)
    with pytest.raises(RuntimeError, match='tracking'):
        validate_command(tip, np.eye(3), tip + [0, 0, -.02], np.zeros(6), np.array([.5, 0]), .05, env.cfg)


def test_feedback_buffer_requires_new_timestamp_and_recent_arrival():
    buffer = FeedbackBuffer()
    buffer.update(SimpleNamespace(robot_time=1.))
    assert buffer.read().robot_time == 1.
    with pytest.raises(RuntimeError, match='deadline'):
        buffer.read(previous_time=1., timeout=0.)
    buffer.update(SimpleNamespace(robot_time=1.02))
    assert buffer.read(previous_time=1.).robot_time == 1.02
    buffer.received -= 1.
    with pytest.raises(RuntimeError, match='deadline'):
        buffer.read(timeout=0.)
