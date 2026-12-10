"""Reward functions for the play-dead task.

Kept apart from mdp.py (upstream code) so that merges from upstream stay
conflict-free. The functions mirror the SitStand posture stack, with "trunk
upright" replaced by "trunk oriented like the commanded target".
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

    +1 = exactly like the target, 0 = 90 deg off, -1 = opposite. The target
    slews from upright to on-the-back with the command's posture blend, in
    step with the height and pose targets.
    """
    asset = env.scene[asset_cfg.name]
    gravity = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)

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
    """Linear orientation reward: gradient at every tilt, like body_upright_linear."""
    return _alignment(env, command_name, asset_cfg)


def dead_composite(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    sit_z: float,
    stand_z: float,
    height_std: float = 0.03,
    orientation_std: float = 0.40,
    pose_std: float = 0.40,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Multiplicative goal score: height x orientation x leg pose.

    Same idea as posture_composite: a deficit in any factor collapses the
    whole term, so half-solutions (right height but upright, on the back but
    legs down) do not pay.
    """
    asset = env.scene[asset_cfg.name]
    _, target = microduck_mdp._posture_targets(env, asset, command_name, sit_overrides)
    target_z, z = microduck_mdp._posture_height(env, command_name, sit_z, stand_z)

    height_score = torch.exp(-((z - target_z) / height_std) ** 2)

    # 2 * (1 - cos(angle)) is angle**2 for small angles.
    angle_sq = 2.0 * (1.0 - _alignment(env, command_name, asset_cfg))
    orientation_score = torch.exp(-angle_sq / (orientation_std * orientation_std))

    joint_pos = microduck_mdp._servo_joint_pos(env, asset)[:, joint_indices]
    pose_err_sq = ((joint_pos - target[:, joint_indices]) ** 2).mean(dim=-1)
    pose_score = torch.exp(-pose_err_sq / (pose_std * pose_std))

    return height_score * orientation_score * pose_score


def dead_stillness(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_z: float,
    stand_z: float,
    band_full: float = 0.012,
    band_zero: float = 0.03,
    vel_std: float = 0.05,
    alignment_full: float = 0.9,
    alignment_zero: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward a motionless trunk once the duck has arrived: at the target
    height, oriented like the target, and with the target ramp finished."""
    asset = env.scene[asset_cfg.name]
    target_z, z = microduck_mdp._posture_height(env, command_name, sit_z, stand_z)
    speed = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0).norm(dim=-1)

    flag = env.command_manager.get_command(command_name)[:, 0]
    blend = microduck_mdp._posture_blend(env, command_name)
    ramp_done = ((flag - blend).abs() < 0.02).float()

    t = torch.clamp((band_zero - torch.abs(z - target_z)) / max(band_zero - band_full, 1e-6), 0.0, 1.0)
    height_gate = t * t * (3.0 - 2.0 * t)

    u = torch.clamp(
        (_alignment(env, command_name, asset_cfg) - alignment_zero) / max(alignment_full - alignment_zero, 1e-6),
        0.0,
        1.0,
    )
    orientation_gate = u * u * (3.0 - 2.0 * u)

    return torch.exp(-((speed / vel_std) ** 2)) * height_gate * orientation_gate * ramp_done

def landing_impact(
    env: ManagerBasedRlEnv,
    free_accel: float = 5.0,
    max_excess: float = 8.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalty on hard vertical stops of the trunk (returns values <= 0).

    The vertical acceleration |a_z| is the change of the trunk's vertical speed
    per control step. Up to ``free_accel`` (m/s^2) it costs nothing, so tipping
    over and a soft touchdown stay free. Above that the cost grows with the
    square of the excess, so one hard slap costs far more than the same stop
    spread over several steps. ``max_excess`` caps the cost of a single step.
    """
    asset = env.scene[asset_cfg.name]
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)

    previous = getattr(env, "_playdead_prev_vz", None)
    if previous is None or previous.shape[0] != vz.shape[0]:
        previous = vz.detach().clone()
    accel = (vz - previous) / env.step_dt
    # No carry-over from the previous episode's last step.
    accel = torch.where(env.episode_length_buf <= 1, torch.zeros_like(accel), accel)
    env._playdead_prev_vz = vz.detach().clone()

    excess = torch.clamp(accel.abs() / free_accel - 1.0, min=0.0, max=max_excess)
    return -(excess * excess)