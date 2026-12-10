"""Config checks for the play-dead task (CPU only, no simulation)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mjlab_microduck.tasks import playdead_mdp
from mjlab_microduck.tasks.microduck_playdead_env_cfg import (
    DEAD_HEAD_POSE,
    DEAD_MOUTH,
    DEAD_TARGET_OVERRIDES,
    DEAD_Z,
    make_microduck_playdead_env_cfg,
)
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    SITTING_TARGET_OVERRIDES,
    SIT_Z,
    make_microduck_sitstand_env_cfg,
)


def test_posture_rewards_aim_at_the_dead_pose():
    cfg = make_microduck_playdead_env_cfg()
    for name, term in cfg.rewards.items():
        if "sit_z" in term.params:
            assert term.params["sit_z"] == DEAD_Z, name
        if "sit_overrides" in term.params:
            assert term.params["sit_overrides"] is DEAD_TARGET_OVERRIDES, name
    assert cfg.commands["twist"].sit_z == DEAD_Z


def test_upright_stack_is_replaced_by_lie_on_back():
    cfg = make_microduck_playdead_env_cfg()
    for name in ("upright_linear", "upright_while_tall", "posture_stillness", "posture_composite", "rise_bootstrap", "rise_speed"):
        assert name not in cfg.rewards, name
    assert cfg.rewards["lie_on_back"].func is playdead_mdp.lie_on_back
    for name in ("lie_on_back", "dead_composite", "dead_stillness"):
        assert cfg.rewards[name].weight > 0, name


def test_every_curriculum_points_at_an_existing_term():
    cfg = make_microduck_playdead_env_cfg()
    for name, term in cfg.curriculum.items():
        params = term.params or {}
        if "reward_name" in params:
            assert params["reward_name"] in cfg.rewards, name
        if "event_name" in params:
            assert params["event_name"] in cfg.events, name
        if "command_name" in params:
            assert params["command_name"] in cfg.commands, name


def test_command_is_one_way_and_falls_do_not_end_the_episode():
    cfg = make_microduck_playdead_env_cfg()
    assert cfg.commands["twist"].sit_prob == 1.0
    assert "fell_over" not in cfg.terminations


def test_sitstand_is_left_untouched():
    make_microduck_playdead_env_cfg()
    cfg = make_microduck_sitstand_env_cfg()
    assert cfg.rewards["posture_height"].params["sit_z"] == SIT_Z
    assert cfg.rewards["posture_pose_legs"].params["sit_overrides"] is SITTING_TARGET_OVERRIDES
    assert cfg.commands["twist"].sit_prob == 0.5
    assert "upright_linear" in cfg.rewards


def _fake_env(vertical_speeds, step_dt=0.02):
    """Minimal stand-in for the env: one robot whose trunk has the given v_z."""
    from types import SimpleNamespace

    import torch

    data = SimpleNamespace(root_link_lin_vel_w=torch.zeros(1, 3))
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)},
        step_dt=step_dt,
        episode_length_buf=torch.tensor([5]),
    )

    def run():
        values = []
        for vz in vertical_speeds:
            data.root_link_lin_vel_w = torch.tensor([[0.0, 0.0, vz]])
            values.append(float(playdead_mdp.landing_impact(env)[0]))
        return values

    return run


def test_landing_impact_is_a_penalty_with_positive_weight():
    cfg = make_microduck_playdead_env_cfg()
    assert cfg.rewards["landing_impact"].func is playdead_mdp.landing_impact
    assert cfg.rewards["landing_impact"].weight > 0  # the function itself returns <= 0


def test_landing_impact_ignores_gentle_motion_and_punishes_a_hard_stop():
    # Speeding up at 4 m/s^2 (below the 5 m/s^2 free band): no cost.
    gentle = _fake_env([0.0, -0.08, -0.16, -0.24])()
    assert all(value == 0.0 for value in gentle)

    # Falling at 0.6 m/s and stopping within one step (30 m/s^2): costly.
    hard = _fake_env([-0.6, -0.6, 0.0])()
    assert hard[1] == 0.0
    assert hard[2] < -20.0

    # The same stop spread over six steps (5 m/s^2 each): free.
    soft = _fake_env([-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0])()
    assert all(abs(value) < 1e-6 for value in soft)

    # Never positive, and capped per step.
    crash = _fake_env([-3.0, 0.0])()
    assert -64.0 - 1e-6 <= crash[1] <= 0.0


REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def infer_script():
    """scripts/infer_policy.py, loaded as a module (it is not part of the package)."""
    spec = importlib.util.spec_from_file_location("infer_policy", REPO / "scripts" / "infer_policy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _zero_policy(path, n_obs=65, n_actions=15):
    """An ONNX policy of the right shape that always outputs zeros."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    weights = numpy_helper.from_array(np.zeros((n_obs, n_actions), dtype=np.float32), "W")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "W"], ["actions"])],
        "zero_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, n_obs])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, n_actions])],
        [weights],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return str(path)


def test_infer_script_mirrors_the_trained_commands(infer_script):
    # The script hardcodes these so that it does not have to import torch.
    assert tuple(infer_script.PLAYDEAD_HEAD_POSE) == tuple(DEAD_HEAD_POSE)
    assert infer_script.PLAYDEAD_MOUTH == DEAD_MOUTH


def test_infer_script_play_dead_key_swaps_policy_and_commands(infer_script, tmp_path, monkeypatch):
    import mujoco

    monkeypatch.chdir(REPO)
    model = mujoco.MjModel.from_xml_path(infer_script.MICRODUCK_XML)
    data = mujoco.MjData(model)
    policy = infer_script.PolicyInference(
        model,
        data,
        walking_onnx_path=_zero_policy(tmp_path / "walk.onnx"),
        playdead_onnx_path=_zero_policy(tmp_path / "playdead.onnx"),
        new_cmd_obs=True,
        use_projected_gravity=True,
    )
    policy.set_mouth(infer_script.MOUTH_CLOSED)
    policy.head_offset[:] = (0.1, 0.2, -0.3, 0.1)  # a head command of the walking policy
    policy.set_vel_cmd(0.2, 0.0, 0.0)
    assert policy.current_policy == "walking"

    policy.toggle_playdead()
    assert policy.current_policy == "playdead"
    assert policy.ort_session is policy.playdead_session
    assert policy.command[0] == 1.0 and not policy.command[1:3].any()  # posture flag
    assert np.allclose(policy.command[3:7], DEAD_HEAD_POSE)
    assert not policy.command[7:13].any()
    obs = policy.get_observations()
    assert obs.shape == (65,)
    assert obs[-1] == pytest.approx(DEAD_MOUTH)

    policy.set_vel_cmd(0.3, 0.0, 0.0)  # arrow keys must not switch policies while dead
    assert policy.current_policy == "playdead"
    assert policy.command[0] == 1.0

    policy.toggle_playdead()
    assert policy.current_policy == "walking"
    assert policy.ort_session is policy.walking_session
    assert not policy.command[0:3].any()  # hand back at rest
    assert np.allclose(policy.command[3:7], (0.1, 0.2, -0.3, 0.1))  # head command restored
    assert policy.get_observations()[-1] == pytest.approx(infer_script.MOUTH_CLOSED)


def test_infer_script_mixes_policies_with_and_without_beak(infer_script, tmp_path, monkeypatch):
    # Pollen's published policies drive 14 joints (61-D obs), the play-dead policy 15 (65-D).
    import mujoco

    monkeypatch.chdir(REPO)
    model = mujoco.MjModel.from_xml_path(infer_script.MICRODUCK_XML)
    data = mujoco.MjData(model)
    policy = infer_script.PolicyInference(
        model,
        data,
        walking_onnx_path=_zero_policy(tmp_path / "walk.onnx", n_obs=61, n_actions=14),
        playdead_onnx_path=_zero_policy(tmp_path / "playdead.onnx"),
        new_cmd_obs=True,
        use_projected_gravity=True,
    )
    policy.set_mouth(infer_script.MOUTH_CLOSED)
    assert policy.n_joints == 14 and "mouth" not in policy.policy_joint_names
    assert policy.get_observations().shape == (61,)
    assert policy.infer().shape == (14,)
    walking_action = np.arange(1, 15, dtype=np.float32)
    policy.last_action = walking_action.copy()

    policy.toggle_playdead()
    assert policy.n_joints == 15 and policy.policy_joint_names[9] == "mouth"
    assert policy.get_observations().shape == (65,)
    # The last action is carried over; the new mouth entry holds the mouth where it was.
    assert np.allclose(np.delete(policy.last_action, 9), walking_action)
    assert policy.last_action[9] == pytest.approx(infer_script.MOUTH_CLOSED)
    assert policy.infer().shape == (15,)
    assert len(policy.full_targets(policy.default_pose)) == model.nu

    dead_action = np.arange(1, 16, dtype=np.float32)
    policy.last_action = dead_action.copy()
    policy.toggle_playdead()
    assert policy.n_joints == 14
    assert policy.get_observations().shape == (61,)
    assert np.allclose(policy.last_action, np.delete(dead_action, 9))
    assert policy.infer().shape == (14,)
    targets = policy.full_targets(policy.default_pose)
    assert len(targets) == model.nu
    assert targets[9] == pytest.approx(infer_script.MOUTH_CLOSED)  # the mouth holds its target
