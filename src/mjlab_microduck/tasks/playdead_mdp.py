"""Reward functions for the play-dead task.

Kept apart from mdp.py (upstream code) so that merges from upstream stay
conflict-free.
"""

import torch

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.tasks import mdp as microduck_mdp

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

# Direction of gravity seen from the trunk (unit vectors, trunk +x = forward).
UPRIGHT_GRAVITY = (0.0, 0.0, -1.0)  # standing
BACK_GRAVITY = (-1.0, 0.0, 0.0)  # resting on the back, measured with scripts/find_pose.py


def _alignment(env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """How well the trunk orientation matches the commanded target, per env.

    +1 = exactly like the target, 0 = 90 deg off, -1 = opposite.
    """
    asset = env.scene[asset_cfg.name]
    gravity = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)

    # The target slews from upright to on-the-back with the posture blend (0..1).
    blend = microduck_mdp._posture_blend(env, command_name).unsqueeze(-1)
    upright = torch.tensor(UPRIGHT_GRAVITY, device=env.device)
    back = torch.tensor(BACK_GRAVITY, device=env.device)
    target = (1.0 - blend) * upright + blend * back
    target = target / target.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    return (gravity * target).sum(dim=-1)


def lie_on_back(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Linear orientation reward: +1 when the trunk is oriented like the target."""
    return _alignment(env, command_name, asset_cfg)