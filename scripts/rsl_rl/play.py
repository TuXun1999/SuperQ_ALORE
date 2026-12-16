# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Number of rollout frames to export.")
parser.add_argument(
    "--video_fps",
    type=int,
    default=None,
    help="Output video FPS. Defaults to control frequency (1 / step_dt).",
)
parser.add_argument(
    "--video_folder",
    type=str,
    default=None,
    help="Optional output folder for videos. Defaults to '<checkpoint_dir>/videos/play'.",
)
parser.add_argument(
    "--video_name_prefix",
    type=str,
    default="play",
    help="Filename prefix for exported video files.",
)
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--visualize-base-command",
    action="store_true",
    help="Show env 0's vx, vy (m/s), and vtheta (rad/s) commands sent to ReLIC in a Tk window, "
    "with 10 seconds of simulation-time history. Requires a desktop display.",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import time

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
import SuperQ_ALORE.tasks  # noqa: F401
import torch
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
)
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config
from rsl_rl.runners import DistillationRunner, OnPolicyRunner
from SuperQ_ALORE.rsl_rl.on_policy_runner_superqalore import OnPolicyRunnerSuperQALORE
from SuperQ_ALORE.rsl_rl.on_policy_runner_grasp_ranking import OnPolicyRunnerGraspRanking

def _estimate_step_dt_from_cfg(env_cfg) -> float:
    """Estimate environment step time from sim dt and decimation."""
    sim_dt = float(getattr(getattr(env_cfg, "sim", None), "dt", 1.0 / 60.0))
    decimation = int(getattr(env_cfg, "decimation", 1) or 1)
    return sim_dt * decimation

@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    if args_cli.video and args_cli.video_length <= 0:
        raise ValueError(f"--video_length must be positive when --video is set, got {args_cli.video_length}.")

    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")

    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_folder = args_cli.video_folder or os.path.join(log_dir, "videos", "play")
        video_folder = os.path.abspath(video_folder)
        os.makedirs(video_folder, exist_ok=True)

        est_step_dt = _estimate_step_dt_from_cfg(env_cfg)
        render_fps = (
            int(args_cli.video_fps)
            if args_cli.video_fps is not None and int(args_cli.video_fps) > 0
            else max(1, int(round(1.0 / max(1.0e-4, est_step_dt))))
        )
        try:
            if hasattr(env, "metadata") and isinstance(env.metadata, dict):
                env.metadata["render_fps"] = render_fps
            if hasattr(env, "unwrapped") and hasattr(env.unwrapped, "metadata") and isinstance(env.unwrapped.metadata, dict):
                env.unwrapped.metadata["render_fps"] = render_fps
        except Exception:
            pass

        video_kwargs = {
            "video_folder": video_folder,
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "name_prefix": args_cli.video_name_prefix,
            "fps": render_fps,
            "disable_logger": True,
        }
        print(f"[INFO] Video FPS set to: {render_fps}")
        print(f"[INFO] Video output folder: {video_folder}")
        print(f"[INFO] Video name prefix: {args_cli.video_name_prefix}")
        print("[INFO] Recording videos during playback.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "OnPolicyRunnerSuperQALORE":
        runner = OnPolicyRunnerSuperQALORE(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "OnPolicyRunnerGraspRanking":
        runner = OnPolicyRunnerGraspRanking(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    vy_clip = 0.3 if isinstance(getattr(env_cfg.scene, "target_object", None), ArticulationCfg) else 0.0
    action_clip = torch.tensor(
        [0.6, vy_clip, 0.6, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0, 0, 0], device=env.unwrapped.device
    )

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    base_command_visualizer = None
    try:
        if args_cli.visualize_base_command:
            from base_command_visualizer import BaseCommandVisualizer

            base_command_term = env.unwrapped.action_manager.get_term("high_level_action")
            # Read the actual ReLIC input, including the initial gripper-closing
            # hold, rather than the unprocessed policy output or measured motion.
            if not hasattr(base_command_term, "_cached_base_velocity"):
                raise ValueError("--visualize-base-command requires a high_level_action with ReLIC base commands.")
            base_command_visualizer = BaseCommandVisualizer()

        # Reset through the wrapper so video recording is initialized correctly.
        obs, _ = env.reset()
        timestep = 0
        simulation_time = 0.0
        # simulate environment
        while simulation_app.is_running():
            start_time = time.time()
            # run everything in inference mode
            with torch.inference_mode():
                # agent stepping
                actions = policy(obs)
                actions = torch.clamp(actions, -action_clip, action_clip)
                # env stepping
                obs, _, dones, _ = env.step(actions)
                # reset recurrent states for episodes that have terminated
                policy_nn.reset(dones)
                simulation_time += dt
                if base_command_visualizer is not None:
                    try:
                        # Transfer env 0's forward speed, lateral speed, and yaw rate.
                        vx, vy, vtheta = base_command_term._cached_base_velocity[0, :3].detach().cpu().tolist()
                        if not base_command_visualizer.update(
                            vx=vx, vy=vy, vtheta=vtheta, simulation_time=simulation_time
                        ):
                            base_command_visualizer = None
                    except Exception as error:
                        print(f"[WARN] Base command visualization disabled: {error}")
                        base_command_visualizer.close()
                        base_command_visualizer = None
            if args_cli.video:
                timestep += 1
                print("[INFO] Recording video step: {}/{}".format(timestep, args_cli.video_length))
                # Exit the play loop after recording one video
                if timestep >= args_cli.video_length:
                    break

            # time delay for real-time evaluation
            sleep_time = dt - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        try:
            if base_command_visualizer is not None:
                base_command_visualizer.close()
        finally:
            env.close()

    if args_cli.video:
        print(f"[INFO] Video export completed. Check folder: {video_folder}")


if __name__ == "__main__":
    # run the main function
    try:
        main()
    finally:
        # close sim app even if playback or display initialization fails
        simulation_app.close()
