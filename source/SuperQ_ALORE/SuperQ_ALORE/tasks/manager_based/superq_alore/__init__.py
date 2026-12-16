# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="Template-Superq-Alore-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.superq_alore_env_cfg:SuperqAloreEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_grasp_ranking_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerGraspRankingCfg",
        "rsl_rl_superqalore_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPOSuperQALORERunnerCfg", 
    },
)

# YAML-selected articulated-object training environment.  This is intentionally a
# separate registration so existing rigid-object training runs are unchanged.
gym.register(
    id="Template-Superq-Alore-Articulated-Object-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.articulated_object_env_cfg:ArticulatedObjectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ArticulatedObjectPPORunnerCfg",
        "rsl_rl_grasp_ranking_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ArticulatedObjectPPORunnerGraspRankingCfg",
        "rsl_rl_superqalore_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPOSuperQALORERunnerCfg",
    },
)

gym.register(
    id="Template-Superq-Alore-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.superq_alore_env_cfg:SuperqAloreEnvPlayCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_grasp_ranking_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerGraspRankingCfg",
        "rsl_rl_superqalore_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPOSuperQALORERunnerCfg",
    },
)

gym.register(
    id="Joint-Teleoperation",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_teleoperation_env:JointTeleoperationEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_superqalore_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPOSuperQALORERunnerCfg", 
    },
)

# Grasp Ranking Environments
gym.register(
    id="Grasp-Ranking-PLAY",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.grasp_ranking_env:GraspRankingEnvPlayCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_grasp_ranking_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerGraspRankingCfg",
    },
)

gym.register(
    id="Grasp-Ranking-EVAL",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.grasp_ranking_env:GraspRankingEnvEvalCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_grasp_ranking_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerGraspRankingCfg",
    },
)

# Articulated-object comparisons keep the object-trained observation layout and
# use the upper assembly instead of the rigid-object root pose.
gym.register(
    id="Grasp-Ranking-Articulated-Object-EVAL",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.grasp_ranking_env_articulated_object:GraspRankingArticulatedObjectEnvEvalCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ArticulatedObjectPPORunnerCfg",
        "rsl_rl_grasp_ranking_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ArticulatedObjectPPORunnerGraspRankingCfg",
    },
)

gym.register(
    id="Grasp-Ranking-Articulated-Object-PLAY",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.grasp_ranking_env_articulated_object:GraspRankingArticulatedObjectEnvPlayCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ArticulatedObjectPPORunnerCfg",
        "rsl_rl_grasp_ranking_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ArticulatedObjectPPORunnerGraspRankingCfg",
    },
)

# Compatibility for existing launch commands; new code uses Articulated-Object.
for legacy_id, task_id in (
    ("Template-Superq-Alore-Articulated-Chair-v0", "Template-Superq-Alore-Articulated-Object-v0"),
    ("Grasp-Ranking-Articulated-Chair-EVAL", "Grasp-Ranking-Articulated-Object-EVAL"),
    ("Grasp-Ranking-Articulated-Chair-PLAY", "Grasp-Ranking-Articulated-Object-PLAY"),
):
    gym.register(
        id=legacy_id, entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True, kwargs=gym.spec(task_id).kwargs.copy(),
    )
