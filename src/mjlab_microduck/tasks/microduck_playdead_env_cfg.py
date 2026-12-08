"""Microduck play-dead task (work in progress).

Episodic trick: on a trigger ("BANG"), the duck falls over gently, lies on
its back and stays still. This first version is the SitStand env, unchanged;
the play-dead rewards are added in the next steps.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg

from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    MicroduckSitStandRlCfg,
    make_microduck_sitstand_env_cfg,
)


def make_microduck_playdead_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Play-dead env: for now the SitStand env, unchanged."""
    cfg = make_microduck_sitstand_env_cfg(play=play)
    # Play-dead changes to rewards, commands and resets go here (step 3).
    return cfg


# Same PPO hyperparameters as SitStand, new experiment/run name.
MicroduckPlayDeadRlCfg = dataclasses.replace(
    MicroduckSitStandRlCfg,
    experiment_name="playdead",
    run_name="playdead",
)