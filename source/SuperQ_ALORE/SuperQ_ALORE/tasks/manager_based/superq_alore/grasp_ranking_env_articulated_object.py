# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Grasp-ranking evaluation environments for the selected articulated object.

Keep the training observation layout and the configured upper-assembly
reference. Catalog entries select robot pre-grasps; the scene always contains
the object articulation, including its passive joints and authored materials.
"""

import torch

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from SuperQ_ALORE.assets.object_catalog import ARM_JOINT_NAMES_IN_ORDER, OBJECT_CATALOG

from .articulated_object_env_cfg import (
    ArticulatedObjectCommandsCfg,
    ArticulatedObjectEnvCfg,
    ArticulatedObjectEventCfg,
    ArticulatedObjectSceneCfg,
    ArticulatedObjectTerminationsCfg,
)
from .mdp import articulated_object as object_mdp
from .mdp import object_management


def reset_articulated_object_robot_pose_grasp_ranking(
    env,
    env_ids: torch.Tensor,
    object_idx: int = 0,
    pose_idx: int | list[int] | torch.Tensor = 0,
) -> None:
    """Assign scalar or per-env pre-grasps and reset the complete articulation.

    Only the requested environments' catalog buffers are changed. Running this
    as a reset event also resets action/observation histories and contact sensors
    through the normal environment reset path.
    """
    env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long).flatten()
    if env_ids.numel() == 0:
        return
    if not 0 <= object_idx < len(OBJECT_CATALOG):
        raise ValueError(f"Invalid catalog object_idx={object_idx}.")
    poses = OBJECT_CATALOG[object_idx].poses
    pose_indices = torch.as_tensor(pose_idx, device=env.device, dtype=torch.long).flatten()
    # Reset events can receive a subset after a physics failure, while pose_idx
    # still contains the rollout's selection for every parallel environment.
    if pose_indices.numel() == 1:
        pose_indices = pose_indices.expand(env_ids.numel())
    elif pose_indices.numel() == env.num_envs:
        pose_indices = pose_indices[env_ids]
    if pose_indices.numel() != env_ids.numel():
        raise ValueError("pose_idx must be scalar, per-reset-env, or per-environment.")
    if torch.any((pose_indices < 0) | (pose_indices >= len(poses))):
        raise ValueError(f"pose_idx must be in [0, {len(poses) - 1}] for object_idx={object_idx}.")

    object_management.ensure_catalog_state(env)
    robot_poses = torch.tensor(
        [pose.position + pose.orientation for pose in poses],
        dtype=env.active_robot_pose.dtype,
        device=env.device,
    )
    arm_references = torch.tensor(
        [[pose.joint_positions[name] for name in ARM_JOINT_NAMES_IN_ORDER] for pose in poses],
        dtype=env.active_arm_joint_reference.dtype,
        device=env.device,
    )
    env.active_object_indices[env_ids] = object_idx
    env.active_pose_indices[env_ids] = pose_indices
    env.active_robot_pose[env_ids] = robot_poses[pose_indices]
    env.active_arm_joint_reference[env_ids] = arm_references[pose_indices]
    object_mdp.reset_articulated_object_and_robot_from_catalog_pose(
        env, env_ids, position_range=(0.0, 0.0), velocity_range=(0.0, 0.0)
    )


@configclass
class ArticulatedObjectGraspRankingEventsCfg(ArticulatedObjectEventCfg):
    """Catalog pre-grasps sharing sampled object physics across comparisons."""

    reset_object_and_robot = EventTerm(
        func=reset_articulated_object_robot_pose_grasp_ranking,
        mode="reset",
        params={"object_idx": 0, "pose_idx": 0},
    )
    # The command manager samples on reset; the evaluator then installs the
    # shared comparison goals before fetching the first policy observation.
    reset_goal_region = None

    def __post_init__(self) -> None:
        super().__post_init__()
        # configclass exposes inherited mutable terms on instances, not classes.
        # Sample the training distributions once per environment so rollout
        # resets retain the same masses/inertias/materials for every policy.
        self.randomize_object_mass.mode = "startup"
        self.randomize_ground_contact_material.mode = "startup"
        if self.randomize_rear_foot_material is not None:
            self.randomize_rear_foot_material.mode = "startup"


@configclass
class ArticulatedObjectGraspRankingRewardsCfg:
    """Evaluation reads command metrics instead of computing training rewards."""


@configclass
class ArticulatedObjectGraspRankingTerminationsCfg(ArticulatedObjectTerminationsCfg):
    """Keep physics resets; the evaluator handles grasp loss without auto-reset."""

    time_out = None
    # The evaluator monitors object_slide_off() for statistics and optionally
    # stops on grasp loss when ENABLE_OBJECT_SLIDE_OFF is True. Registering it
    # here would reset the object before its final pose can be recorded.
    object_slide_off = None


@configclass
class GraspRankingArticulatedObjectEnvEvalCfg(ArticulatedObjectEnvCfg):
    """Compare ranked, random, and fixed pre-grasps with object-trained policies."""

    scene: ArticulatedObjectSceneCfg = ArticulatedObjectSceneCfg(num_envs=20, env_spacing=4.0)
    events: ArticulatedObjectGraspRankingEventsCfg = ArticulatedObjectGraspRankingEventsCfg()
    commands: ArticulatedObjectCommandsCfg = ArticulatedObjectCommandsCfg()
    rewards: ArticulatedObjectGraspRankingRewardsCfg = ArticulatedObjectGraspRankingRewardsCfg()
    terminations: ArticulatedObjectGraspRankingTerminationsCfg = ArticulatedObjectGraspRankingTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # Preserve every trained observation dimension, term order, scale, and
        # tracked-body-frame accessor; disable sensor noise for repeatable comparisons.
        for group in vars(self.observations).values():
            if hasattr(group, "enable_corruption"):
                group.enable_corruption = False
        self.commands.goal_pose.enable_yaw_curriculum = False
        self.commands.goal_pose.debug_vis = True


@configclass
class GraspRankingArticulatedObjectEnvPlayCfg(GraspRankingArticulatedObjectEnvEvalCfg):
    """Single-environment variant for inspecting an articulated-object policy."""

    scene: ArticulatedObjectSceneCfg = ArticulatedObjectSceneCfg(num_envs=1, env_spacing=4.0)
