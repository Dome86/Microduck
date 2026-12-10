"""Microduck play-dead task (work in progress).

Episodic trick: on a trigger ("BANG"), the duck falls over gently, lies on
its back and stays still, head tilted to the side and beak slightly open.

Built as a variant of the SitStand env: the posture command and the gentle
descent machinery are reused, the SIT target becomes the play-dead pose, and
the "stay upright" rewards are replaced by "lie on the back" (playdead_mdp).
One direction only: getting up again is the StandUp policy's job.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg

from mjlab_microduck import layout as _layout
from mjlab_microduck.tasks import playdead_mdp
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    STAND_Z,
    MicroduckSitStandRlCfg,
    make_microduck_sitstand_env_cfg,
)

# Play-dead target, measured with scripts/find_pose.py (duck resting on its back).
DEAD_Z = 0.045  # trunk height (m)
DEAD_TARGET_OVERRIDES = _layout.by_name({
    "left_hip_pitch": -1.5,
    "left_knee": 0.0,
    "left_ankle": 0.0,
    "right_hip_pitch": 1.5,
    "right_knee": 0.0,
    "right_ankle": 0.0,
})
_LEG_JOINTS = list(_layout.LEGS)

# Head and beak while playing dead. Head values are offsets from HOME:
# (neck_pitch, head_pitch, head_yaw, head_roll).
DEAD_HEAD_POSE = (0.0, 0.0, 0.5, 0.3)
DEAD_MOUTH = 0.2

# Weight of the landing_impact penalty (0 = run 1 behaviour).
LANDING_IMPACT_WEIGHT = 10.0

# Rewards and events that only make sense for an upright sit/stand.
_UPRIGHT_REWARDS = ("upright_linear", "upright_while_tall", "posture_stillness", "posture_composite")
_RISE_REWARDS = ("rise_bootstrap", "rise_speed")
_SEATED_EVENTS = ("seated_head_jerk", "seated_tip")
_OBSOLETE_CURRICULA = ("rise_speed_weight", "seated_head_jerk_prob", "seated_tip_range", "head_pose_range")


def make_microduck_playdead_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Play-dead env: SitStand with the play-dead pose as its lower target."""
    cfg = make_microduck_sitstand_env_cfg(play=play)

    # Re-aim every posture reward from the SIT target to the play-dead target.
    for term in cfg.rewards.values():
        if "sit_overrides" in term.params:
            term.params["sit_overrides"] = DEAD_TARGET_OVERRIDES
        if "sit_z" in term.params:
            term.params["sit_z"] = DEAD_Z
    cfg.commands["twist"].sit_z = DEAD_Z

    # Orientation: drop "stay upright" and "rise", add "lie on the back".
    for name in _UPRIGHT_REWARDS + _RISE_REWARDS:
        del cfg.rewards[name]
    cfg.rewards["lie_on_back"] = RewardTermCfg(
        func=playdead_mdp.lie_on_back,
        weight=2.5,
        params={"command_name": "twist"},
    )
    cfg.rewards["dead_composite"] = RewardTermCfg(
        func=playdead_mdp.dead_composite,
        weight=3.0,
        params={
            "command_name": "twist",
            "sit_overrides": DEAD_TARGET_OVERRIDES,
            "joint_indices": _LEG_JOINTS,
            "sit_z": DEAD_Z,
            "stand_z": STAND_Z,
        },
    )
    cfg.rewards["dead_stillness"] = RewardTermCfg(
        func=playdead_mdp.dead_stillness,
        weight=2.0,
        params={"command_name": "twist", "sit_z": DEAD_Z, "stand_z": STAND_Z},
    )

    # Fall fast, land softly: hard vertical stops of the trunk cost extra.
    cfg.rewards["landing_impact"] = RewardTermCfg(
        func=playdead_mdp.landing_impact,
        weight=LANDING_IMPACT_WEIGHT,
    )
    # One direction only: the command is always "play dead". Most episodes
    # start standing; some start already on the back, so the policy meets the
    # goal state (and its reward) from the first iteration.
    cfg.commands["twist"].sit_prob = 1.0
    cfg.events["set_ground_state"].params.update(
        standing_prob=0.7,
        face_up_prob=0.3,
        sitting_prob=0.0,
        prone_z_min=DEAD_Z + 0.005,
        prone_z_max=DEAD_Z + 0.015,
    )

    # Seated-only perturbations and their curricula do not apply.
    for name in _SEATED_EVENTS:
        del cfg.events[name]
    for name in _OBSOLETE_CURRICULA:
        del cfg.curriculum[name]

    # Head to the side and beak slightly open: constant commands.
    cfg.commands["head_pose"].ranges = tuple((value, value) for value in DEAD_HEAD_POSE)
    cfg.commands["mouth"].zero_command_prob = 0.0
    cfg.commands["mouth"].ranges = ((DEAD_MOUTH, DEAD_MOUTH),)

    return cfg


# Same PPO hyperparameters as SitStand, new experiment/run name.
MicroduckPlayDeadRlCfg = dataclasses.replace(
    MicroduckSitStandRlCfg,
    experiment_name="playdead",
    run_name="playdead",
)
