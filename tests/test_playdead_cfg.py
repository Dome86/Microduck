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
