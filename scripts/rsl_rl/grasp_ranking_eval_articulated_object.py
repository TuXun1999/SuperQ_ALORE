# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare grasp-ranking and fixed-grasp policies trained on an articulated object.

Like grasp_ranking_eval.py, evaluate the shared policy with ranked/random
grasps, followed by one PPO baseline per catalog grasp. All rollouts use the
same per-environment goals and the object's configured upper-body link.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip
from evaluation_results import EvaluationResults

# Sliding is always counted for statistics. Set to True to also end the attempt
# and mark it unsuccessful when object_slide_off() detects grasp loss.
ENABLE_OBJECT_SLIDE_OFF = False

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--video", action="store_true", help="Record a separate video for each comparison rollout.")
parser.add_argument("--video_length", type=int, default=200, help="Frames to record from each rollout's start.")
parser.add_argument("--video_fps", type=int, default=None, help="Output FPS; defaults to the control frequency.")
parser.add_argument(
    "--video_folder", type=str, default=None, help="Defaults to '<ranking checkpoint dir>/videos/eval'."
)
parser.add_argument("--video_name_prefix", type=str, default="", help="Optional prefix for rollout video filenames.")
parser.add_argument("--disable_fabric", action="store_true", help="Use USD I/O instead of Fabric.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of parallel evaluation environments.")
parser.add_argument("--task", type=str, default="Grasp-Ranking-Articulated-Object-EVAL")
parser.add_argument("--agent", type=str, default="rsl_rl_grasp_ranking_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None, help="Random seed for goals and random grasp selections.")
parser.add_argument("--real-time", action="store_true", help="Pace evaluation at the simulation control frequency.")
parser.add_argument(
    "--num_grasp_poses", type=int, default=None, help="Candidate count; defaults to all active catalog poses."
)
parser.add_argument(
    "--object_name", type=str, default=None, help="Run-directory label; defaults to the active YAML object ID."
)
parser.add_argument("--object_idx", type=int, default=0, help="Catalog object supplying the object's robot pre-grasps.")
parser.add_argument("--target_set_id", type=int, default=None, help="Optional positive target-set label for videos.")
parser.add_argument("--rollout_steps", type=int, default=750, help="Evaluation horizon in control steps.")
parser.add_argument("--results_file", type=str, default=None, help="Optional CSV file for per-rollout statistics.")
parser.add_argument(
    "--checkpoint_filename", type=str, default="model_7999.pt", help="Filename used for default checkpoint paths."
)
parser.add_argument(
    "--baseline_experiment_name",
    type=str,
    default="SuperQ_ALORE_ArticulatedObjects",
    help="Experiment folder containing the fixed-grasp PPO runs.",
)
parser.add_argument(
    "--baseline_checkpoints",
    type=str,
    nargs="+",
    default=None,
    help="Explicit PPO checkpoint paths, in catalog pose order; one per evaluated grasp.",
)
parser.add_argument(
    "--vy_limit", type=float, default=0.3, help="Lateral limit in m/s; matches train.py (use 0 for older policies)."
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.video:
    args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Isaac Sim must be running before importing task/environment modules.
import json
import math
import os
import time

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
import SuperQ_ALORE.tasks  # noqa: F401
import torch

from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from rsl_rl.runners import OnPolicyRunner

from SuperQ_ALORE.assets.object_catalog import ARM_JOINT_NAMES_IN_ORDER, OBJECT_CATALOG
from SuperQ_ALORE.rsl_rl.on_policy_runner_grasp_ranking import OnPolicyRunnerGraspRanking
from SuperQ_ALORE.tasks.manager_based.superq_alore.grasp_ranking_env_articulated_object import (
    GraspRankingArticulatedObjectEnvEvalCfg,
)
from SuperQ_ALORE.tasks.manager_based.superq_alore.mdp import articulated_object as object_mdp
from SuperQ_ALORE.tasks.manager_based.superq_alore.mdp.terminations import object_slide_off


def _validate_args() -> int:
    """Validate the evaluation setup and resolve the active number of grasps."""
    if not 0 <= args_cli.object_idx < len(OBJECT_CATALOG):
        raise ValueError(f"object_idx must be in [0, {len(OBJECT_CATALOG) - 1}].")
    available = len(OBJECT_CATALOG[args_cli.object_idx].poses)
    count = available if args_cli.num_grasp_poses is None else args_cli.num_grasp_poses
    if not 1 <= count <= available:
        raise ValueError(f"num_grasp_poses must be in [1, {available}], got {count}.")
    if args_cli.baseline_checkpoints is not None and len(args_cli.baseline_checkpoints) != count:
        raise ValueError(f"Expected {count} baseline_checkpoints, one for each evaluated grasp.")
    if args_cli.object_name is None:
        args_cli.object_name = OBJECT_CATALOG[args_cli.object_idx].object_id
    args_cli.object_name = args_cli.object_name.strip()
    if not args_cli.object_name:
        raise ValueError("object_name must be a non-empty string.")
    if args_cli.rollout_steps <= 0:
        raise ValueError("rollout_steps must be positive.")
    if args_cli.num_envs is not None and args_cli.num_envs <= 0:
        raise ValueError("num_envs must be positive.")
    if args_cli.video and args_cli.video_length <= 0:
        raise ValueError("video_length must be positive when recording video.")
    if args_cli.target_set_id is not None and args_cli.target_set_id <= 0:
        raise ValueError("target_set_id must be positive when provided.")
    if not math.isfinite(args_cli.vy_limit) or args_cli.vy_limit < 0.0:
        raise ValueError("vy_limit must be finite and non-negative.")
    return count


def _checkpoint_paths(agent_cfg, num_grasp_poses: int) -> list[str]:
    """Resolve the ranking checkpoint and one object PPO checkpoint per grasp."""
    root = os.path.abspath(os.path.join("logs", "rsl_rl"))
    if args_cli.checkpoint:
        ranking = retrieve_file_path(args_cli.checkpoint)
    else:
        experiment = args_cli.experiment_name or agent_cfg.experiment_name
        if args_cli.load_run:
            ranking = get_checkpoint_path(
                os.path.join(root, experiment), args_cli.load_run, args_cli.checkpoint_filename
            )
        else:
            ranking = os.path.join(root, experiment, args_cli.object_name, args_cli.checkpoint_filename)
    baselines = args_cli.baseline_checkpoints
    if baselines is None:
        baselines = [
            os.path.join(
                root,
                args_cli.baseline_experiment_name,
                f"{args_cli.object_name}-grasp-pose-{pose_idx + 1}",
                args_cli.checkpoint_filename,
            )
            for pose_idx in range(num_grasp_poses)
        ]
    paths = [ranking] + [retrieve_file_path(path) for path in baselines]
    for path in paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Evaluation checkpoint not found: {path}")
    return paths


def _build_env(env_cfg, log_dir: str):
    """Create the articulated-object environment and optional per-rollout recorder."""
    env_cfg.log_dir = log_dir
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    video_folder = None
    try:
        if args_cli.video:
            video_folder = os.path.abspath(args_cli.video_folder or os.path.join(log_dir, "videos", "eval"))
            os.makedirs(video_folder, exist_ok=True)
            step_dt = float(env_cfg.sim.dt) * int(env_cfg.decimation)
            fps = args_cli.video_fps if args_cli.video_fps and args_cli.video_fps > 0 else max(1, round(1.0 / step_dt))
            env.metadata["render_fps"] = fps
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=video_folder,
                step_trigger=lambda _step: False,
                video_length=args_cli.video_length,
                name_prefix=args_cli.video_name_prefix,
                fps=fps,
                disable_logger=True,
            )
            print(f"[INFO] Recording rollout videos at {fps} FPS in: {video_folder}")
    except Exception:
        env.close()
        raise
    return env, video_folder


def _filename_component(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)


def _video_rollout_name(policy_type: str, mode: str, pose_idx, rollout_idx: int) -> str:
    if isinstance(pose_idx, torch.Tensor):
        poses = torch.unique(pose_idx).detach().cpu().tolist()
        pose_label = f"pose-{int(poses[0])}" if len(poses) == 1 else "mixed-poses"
    else:
        pose_label = f"pose-{pose_idx}"
    target_label = f"target-set-{args_cli.target_set_id:02d}" if args_cli.target_set_id else "target-set-unspecified"
    parts = [
        target_label,
        _filename_component(args_cli.object_name),
        f"rollout-{rollout_idx:02d}",
        policy_type,
        mode,
        pose_label,
    ]
    if args_cli.video_name_prefix:
        parts.insert(0, _filename_component(args_cli.video_name_prefix))
    return "-".join(parts)


def _build_policy_agent(vec_env, agent_cfg, checkpoint: str):
    """Load a object-trained policy using its registered runner configuration."""
    device = vec_env.unwrapped.device
    agent_cfg.device = device
    runners = {"OnPolicyRunner": OnPolicyRunner, "OnPolicyRunnerGraspRanking": OnPolicyRunnerGraspRanking}
    if agent_cfg.class_name not in runners:
        raise ValueError(f"Unsupported object evaluation runner: {agent_cfg.class_name}")
    runner = runners[agent_cfg.class_name](vec_env, agent_cfg.to_dict(), log_dir=None, device=device)
    print(f"[INFO] Loading model checkpoint from: {checkpoint}")
    runner.load(checkpoint, load_optimizer=False, map_location=device)
    policy = runner.get_inference_policy(device=device)
    policy_nn = runner.alg.policy if hasattr(runner.alg, "policy") else runner.alg.actor_critic
    helper = getattr(runner, "return_agent_helper", None)
    return_agent = helper.return_agent if helper is not None else None
    if return_agent is not None:
        return_agent.to(device).eval()
    return policy, policy_nn, return_agent


def _goal_pose_local_frame(env) -> torch.Tensor:
    """Use the same live upper-tracked-body-frame goal features as grasp-ranking training."""
    return torch.cat(
        (object_mdp.tracked_body_to_goal_pos_local(env), object_mdp.tracked_body_to_goal_rot_local(env)), dim=-1
    )


def _obj_init_pose_robot_frame(env, robot_pose_local: torch.Tensor) -> torch.Tensor:
    """Use the same asset-specific initial-body features as training."""
    return object_mdp.tracked_body_init_pose_in_robot_frame_se2(env, robot_pose_local=robot_pose_local)


def _select_ranked_pose_idx(vec_env, return_agent, num_grasp_poses: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank every candidate independently against each environment's fixed goal."""
    env = vec_env.unwrapped
    goal_features = _goal_pose_local_frame(env)
    scores = []
    poses = OBJECT_CATALOG[args_cli.object_idx].poses
    with torch.inference_mode():
        for pose in poses[:num_grasp_poses]:
            robot_pose = torch.tensor(pose.position + pose.orientation, device=env.device).view(1, 7)
            initial_pose = _obj_init_pose_robot_frame(env, robot_pose)
            arm = torch.tensor(
                [pose.joint_positions[name] for name in ARM_JOINT_NAMES_IN_ORDER[:-1]],
                device=env.device,
                dtype=initial_pose.dtype,
            ).expand(env.num_envs, -1)
            inputs = torch.cat((initial_pose, arm, goal_features), dim=-1)
            score = return_agent(inputs).reshape(env.num_envs, 1)
            if not torch.all(torch.isfinite(score)):
                raise ValueError("The return agent produced non-finite grasp scores.")
            scores.append(score)
    pose_scores = torch.cat(scores, dim=1)
    return torch.argmax(pose_scores, dim=1), pose_scores


def _make_eval_plan(policy_type: str, ranked_pose_idx, random_pose_idx):
    if policy_type == "grasp_ranking":
        return [("ranked", ranked_pose_idx), ("random", random_pose_idx)]
    return [("fixed", int(policy_type.removeprefix("ppo")))]


def _reset_rollout(vec_env, pose_idx, goal_pos_w, goal_quat_w):
    """Install the pre-grasp through reset events, then restore comparison goals."""
    env = vec_env.unwrapped
    reset_cfg = env.event_manager.get_term_cfg("reset_object_and_robot")
    reset_cfg.params["object_idx"] = args_cli.object_idx
    reset_cfg.params["pose_idx"] = pose_idx
    env.event_manager.set_term_cfg("reset_object_and_robot", reset_cfg)
    vec_env.reset()
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    env.command_manager.get_term("goal_pose").set_goal_world(env_ids, goal_pos_w, goal_quat_w)
    # Training groups keep one observation of history. get_observations() alone
    # would return the reset's randomly sampled goal from that history buffer.
    env.obs_buf = env.observation_manager.compute(update_history=True)
    return vec_env.get_observations()


def _read_goal_pose_metrics(
    metrics: dict[str, torch.Tensor], physics_failed: torch.Tensor, slipped: torch.Tensor,
    *, stop_on_slip: bool = True,
) -> dict[str, float]:
    """Summarize poses and optionally mark detected grasp loss as unsuccessful."""
    success = metrics["success_rate"].clone()
    success[physics_failed] = 0.0
    if stop_on_slip:
        success[slipped] = 0.0
    return {
        "success_rate": success.mean().item(),
        # Physics failures auto-reset before step() returns, so their poses are
        # invalid. Grasp loss does not auto-reset, leaving valid pose metrics.
        "tracked_body_to_goal_dist": metrics["tracked_body_to_goal_dist"][~physics_failed].mean().item(),
        "tracked_body_to_goal_yaw_diff": metrics["tracked_body_to_goal_yaw_diff"][~physics_failed].mean().item(),
        "tracked_body_angle_error_degree": metrics["tracked_body_angle_error_degree"][~physics_failed].mean().item(),
        "physics_failure_rate": physics_failed.float().mean().item(),
        "object_slide_off_rate": slipped.float().mean().item(),
    }


def _slide_off_pose_metrics(slipped: torch.Tensor, pose_idx, num_grasp_poses: int) -> dict[str, list]:
    """Count each slipped environment once, in catalog order (list index 0 is pose 1).

    Percentage uses all slipped environments as the denominator. Rate uses all
    environments assigned that pose, and is a fraction between 0 and 1. None
    denotes an undefined value when the corresponding denominator is zero.
    """
    pose_indices = torch.as_tensor(pose_idx, device=slipped.device, dtype=torch.long).reshape(-1).expand_as(slipped)
    assigned_counts = torch.bincount(pose_indices, minlength=num_grasp_poses).cpu().tolist()
    slide_counts = torch.bincount(pose_indices[slipped], minlength=num_grasp_poses).cpu().tolist()
    total_slides = sum(slide_counts)
    return {
        "object_slide_off_count_by_pose": slide_counts,
        "object_slide_off_percentage_by_pose": [
            100.0 * count / total_slides if total_slides else None for count in slide_counts
        ],
        "object_slide_off_rate_by_pose": [
            slipped_count / assigned_count if assigned_count else None
            for slipped_count, assigned_count in zip(slide_counts, assigned_counts)
        ],
    }


def _run_rollout(
    vec_env, policy, policy_nn, obs, action_clip, video_recorder=None, *, pose_idx, num_grasp_poses: int,
):
    """Save each environment at its first failure or at the requested horizon."""
    env = vec_env.unwrapped
    finished = torch.zeros(vec_env.num_envs, dtype=torch.bool, device=vec_env.device)
    physics_failed = torch.zeros_like(finished)
    slipped = torch.zeros_like(finished)
    terminal_metrics = None
    completed_steps = 0

    for step in range(args_cli.rollout_steps):
        if not simulation_app.is_running():
            break
        start = time.monotonic()
        with torch.inference_mode():
            actions = torch.clamp(policy(obs), -action_clip, action_clip)
            actions[finished] = 0.0
            obs, _, dones, _ = vec_env.step(actions)
            active = ~finished
            # Only physics failures auto-reset in the evaluation environment.
            new_physics_failure = active & dones.bool()
            new_slip = active & ~new_physics_failure & object_slide_off(env)
            current_metrics = env.command_manager.get_term("goal_pose").metrics
            if terminal_metrics is None:
                terminal_metrics = {key: value.clone() for key, value in current_metrics.items()}
            else:
                for key, value in current_metrics.items():
                    terminal_metrics[key][active] = value[active]
            physics_failed |= new_physics_failure
            slipped |= new_slip
            finished |= new_physics_failure
            if ENABLE_OBJECT_SLIDE_OFF:
                finished |= new_slip
            policy_nn.reset(dones)

        completed_steps = step + 1
        all_finished = bool(finished.all())
        if video_recorder is not None and video_recorder.recording:
            if completed_steps >= args_cli.video_length or all_finished:
                video_recorder.stop_recording()
        if all_finished:
            break
        if args_cli.real_time:
            time.sleep(max(0.0, env.step_dt - (time.monotonic() - start)))

    metrics = None
    if terminal_metrics is not None:
        metrics = _read_goal_pose_metrics(
            terminal_metrics, physics_failed, slipped, stop_on_slip=ENABLE_OBJECT_SLIDE_OFF,
        )
        metrics.update(_slide_off_pose_metrics(slipped, pose_idx, num_grasp_poses))
    return completed_steps, metrics


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    """Evaluate ranked/random grasps and each fixed-grasp PPO policy."""
    num_grasp_poses = _validate_args()
    if not isinstance(env_cfg, GraspRankingArticulatedObjectEnvEvalCfg):
        raise ValueError("Use an articulated-object evaluation task, such as Grasp-Ranking-Articulated-Object-EVAL.")

    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    if agent_cfg.class_name != "OnPolicyRunnerGraspRanking":
        raise ValueError("--agent must select an OnPolicyRunnerGraspRanking configuration with a return agent.")
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.sim.use_fabric = not args_cli.disable_fabric
    env_cfg.events.reset_object_and_robot.params["object_idx"] = args_cli.object_idx
    checkpoints = _checkpoint_paths(agent_cfg, num_grasp_poses)
    results = EvaluationResults(args_cli.results_file)
    body_name = env_cfg.commands.goal_pose.body_name
    print(f"[INFO] Evaluating object={args_cli.object_name}, tracked_body={body_name}, grasps={num_grasp_poses}")
    print(f"[INFO] Stop on object_slide_off: {ENABLE_OBJECT_SLIDE_OFF}; sliding statistics are always collected.")
    pose_names = [pose.pose_id for pose in OBJECT_CATALOG[args_cli.object_idx].poses[:num_grasp_poses]]
    print(f"[INFO] Sliding statistics pose order: {pose_names}")

    env, video_folder = _build_env(env_cfg, os.path.dirname(checkpoints[0]))
    try:
        vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        policy, policy_nn, return_agent = _build_policy_agent(vec_env, agent_cfg, checkpoints[0])
        if return_agent is None:
            raise RuntimeError("The ranking checkpoint must contain a distilled return agent.")
        policies = [("grasp_ranking", policy, policy_nn)]
        for pose_idx, checkpoint in enumerate(checkpoints[1:]):
            baseline_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
            policy, policy_nn, _ = _build_policy_agent(vec_env, baseline_cfg, checkpoint)
            policies.append((f"ppo{pose_idx}", policy, policy_nn))

        # Sample comparison goals once, after every runner has been initialized.
        # Explicit rollout resets restore these poses before computing policy obs.
        vec_env.reset()
        goal_term = vec_env.unwrapped.command_manager.get_term("goal_pose")
        goal_pos_w, goal_quat_w = goal_term.goal_w.clone(), goal_term.goal_quat_w.clone()
        ranked_pose_idx, scores = _select_ranked_pose_idx(vec_env, return_agent, num_grasp_poses)
        counts = torch.bincount(ranked_pose_idx, minlength=num_grasp_poses).cpu().tolist()
        print(f"[INFO] Ranked grasp selections per pose: {counts}")
        print(f"[INFO] Mean predicted return per pose: {scores.mean(dim=0).cpu().tolist()}")
        random_pose_idx = torch.randint(0, num_grasp_poses, (vec_env.num_envs,), device=vec_env.device)
        action_clip = torch.tensor(
            [0.6, args_cli.vy_limit, 0.6, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.0, 0.0, 0.0],
            device=vec_env.device,
        )
        video_recorder = env if args_cli.video else None
        rollout_idx = 0
        for policy_type, policy, policy_nn in policies:
            for mode, pose_idx in _make_eval_plan(policy_type, ranked_pose_idx, random_pose_idx):
                if not simulation_app.is_running():
                    break
                with torch.inference_mode():
                    obs = _reset_rollout(vec_env, pose_idx, goal_pos_w, goal_quat_w)
                    policy_nn.reset(torch.ones(vec_env.num_envs, dtype=torch.bool, device=vec_env.device))
                if video_recorder is not None:
                    name = _video_rollout_name(policy_type, mode, pose_idx, rollout_idx)
                    video_recorder.start_recording(name)
                    print(f"[INFO] Recording rollout video: {name}.mp4")

                completed_steps, metrics = _run_rollout(
                    vec_env, policy, policy_nn, obs, action_clip, video_recorder,
                    pose_idx=pose_idx, num_grasp_poses=num_grasp_poses,
                )
                if completed_steps:
                    if isinstance(pose_idx, torch.Tensor):
                        pose_label = torch.bincount(pose_idx, minlength=num_grasp_poses).cpu().tolist()
                    else:
                        pose_label = pose_idx
                    metric_fields = [
                        f"{key}={json.dumps(value)}" if isinstance(value, list) else f"{key}={value:.4f}"
                        for key, value in metrics.items()
                    ]
                    print(
                        f"[EVAL] policy_type={policy_type} mode={mode} pose_idx={pose_label} "
                        f"steps={completed_steps} " + " ".join(metric_fields)
                    )
                    results.record(
                        object_name=args_cli.object_name,
                        object_type="articulated",
                        tracked_body_name=body_name,
                        target_set_id=args_cli.target_set_id,
                        seed=env_cfg.seed,
                        policy_type=policy_type,
                        mode=mode,
                        pose_idx=pose_idx.detach().cpu().tolist() if isinstance(pose_idx, torch.Tensor) else pose_idx,
                        steps=completed_steps,
                        **metrics,
                    )
                if video_recorder is not None and video_recorder.recording:
                    video_recorder.stop_recording()
                rollout_idx += 1
    finally:
        env.close()
    if args_cli.video:
        print(f"[INFO] Video export completed. Check folder: {video_folder}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
