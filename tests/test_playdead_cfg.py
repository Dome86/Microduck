"""Config checks for the play-dead task (CPU only, no simulation)."""

from mjlab_microduck.tasks import playdead_mdp
from mjlab_microduck.tasks.microduck_playdead_env_cfg import (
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
