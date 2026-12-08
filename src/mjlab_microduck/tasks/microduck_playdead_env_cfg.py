"""Microduck play-dead task (work in progress).

Episodic trick: on a trigger ("BANG"), the duck falls over gently, lies on
its back and stays still. This first version is the SitStand env, unchanged;
the play-dead rewards are added in the next steps.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab_microduck import layout as _layout
from mjlab.managers import RewardTermCfg
from mjlab_microduck.tasks import playdead_mdp

from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    MicroduckSitStandRlCfg,
    make_microduck_sitstand_env_cfg,

)

DEAD_Z = 0.045  # trunk height (m)
DEAD_TARGET_OVERRIDES = _layout.by_name({
    "left_hip_pitch": -1.5,
    "left_knee": -0.0,
    "left_ankle": 0.0,
    "right_hip_pitch": 1.5,
    "right_knee": 0.0,
    "right_ankle": 0.0,
})

def make_microduck_playdead_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Play-dead env: for now the SitStand env, unchanged."""
    cfg = make_microduck_sitstand_env_cfg(play=play)
    # Re-aim every posture reward from the SIT target to the play-dead target.
    for term in cfg.rewards.values():
        if "sit_overrides" in term.params:
            term.params["sit_overrides"] = DEAD_TARGET_OVERRIDES
        if "sit_z" in term.params:
            term.params["sit_z"] = DEAD_Z
    cfg.commands["twist"].sit_z = DEAD_Z
    # Orientation: drop "stay upright", add "lie on the back".
    for name in ("upright_linear", "upright_while_tall"):
        del cfg.rewards[name]
    cfg.rewards["lie_on_back"] = RewardTermCfg(
        func=playdead_mdp.lie_on_back,
        weight=2.5,
        params={"command_name": "twist"},
    )
    return cfg


# Same PPO hyperparameters as SitStand, new experiment/run name.
MicroduckPlayDeadRlCfg = dataclasses.replace(
    MicroduckSitStandRlCfg,
    experiment_name="playdead",
    run_name="playdead",
)