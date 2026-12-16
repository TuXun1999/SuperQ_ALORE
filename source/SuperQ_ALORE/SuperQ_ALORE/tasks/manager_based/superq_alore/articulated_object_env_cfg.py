"""Training configuration for the articulated object selected in pre_grasping.yaml.

This module is intentionally parallel to ``superq_alore_env_cfg.py``.  It does
not alter the rigid-object scene, catalog spawning, rewards, or registration.
"""

from dataclasses import MISSING
import math
import re

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from SuperQ_ALORE.assets.spot.spot import SPOT_ARM_CFG
from SuperQ_ALORE.assets.articulated_object import get_articulated_object_asset
from SuperQ_ALORE.tasks.manager_based.superq_alore import mdp
from SuperQ_ALORE.tasks.manager_based.superq_alore.mdp import scene as scene_mdp
from SuperQ_ALORE.tasks.manager_based.superq_alore.mdp import articulated_object as object_mdp
from SuperQ_ALORE.tasks.manager_based.superq_alore.mdp.commands.articulated_object_goal_pose_command import (
    ArticulatedObjectGoalPoseCommandCfg,
)

from .superq_alore_env_cfg import (
    ActionsCfg,
    CommandsCfg,
    EventCfg,
    ObservationsCfg,
    RewardsCfg,
    TerminationsCfg,
)


# Observe all ground contacts, but randomize wheel and rubber-foot links separately.
GROUND_CONTACT_BODY_NAMES = "wheel_.*|Wheel_.*|rear_foot_.*"
WHEEL_CONTACT_BODY_NAMES = "wheel_.*|Wheel_.*"
REAR_FOOT_CONTACT_BODY_NAMES = "rear_foot_.*"


@configclass
class ArticulatedObjectSceneCfg(InteractiveSceneCfg):
    """Scene containing the selected free-base object articulation per environment."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = MISSING
    target_object: ArticulationCfg = scene_mdp.create_articulated_target_object_cfg()

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, update_period=0.005, track_air_time=False
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
    )


@configclass
class ArticulatedObjectCommandsCfg(CommandsCfg):
    """Goal commands expressed at the selected object's upper-body link."""

    goal_pose = ArticulatedObjectGoalPoseCommandCfg(
        body_name=get_articulated_object_asset().tracked_body_name,
        resampling_time_range=(1e6, 1e6),
        enable_yaw_curriculum=False,
        curriculum_iterations_per_level=1000,
        curriculum_initial_yaw_range=(0.0, 0.0),
        curriculum_yaw_step=math.pi / 18.0,
        curriculum_max_yaw=math.pi / 2.0,
        # The object command's debug visualizer is a non-physical hollow green
        # ground square plus a heading arrow at the target upper-body pose.
        # Keep it off during vectorized training; enable it for an interactive,
        # small-env debug run.
        debug_vis=False,
        debug_vis_keypoints=False,
        debug_vis_keypoint_radius=0.04,
        ranges=ArticulatedObjectGoalPoseCommandCfg.Ranges(
            pos_x=(-1.0, 1.0),
            pos_y=(-1.0, 1.0),
            pos_z=(0.0, 0.0),
            yaw=(-math.pi/2, math.pi/2),
        ),
    )


@configclass
class ArticulatedObjectObservationsCfg(ObservationsCfg):
    """Base observations with object-state terms tracking the selected upper body."""

    def __post_init__(self) -> None:
        self.policy.obj_pose_in_robot_frame = ObsTerm(
            func=object_mdp.tracked_body_pose_in_robot_frame_se2, scale=1.0
        )
        self.policy.obj_to_goal_pos_local = ObsTerm(
            func=object_mdp.tracked_body_to_goal_pos_local,
            params={"goal_term_name": "goal_pose"},
            noise=Unoise(n_min=-0.02, n_max=0.02),
            scale=1.0,
        )
        self.policy.obj_to_goal_rot_local = ObsTerm(
            func=object_mdp.tracked_body_to_goal_rot_local,
            params={"goal_term_name": "goal_pose"},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            scale=1.0,
        )

        self.grasp_ranking.obj_init_pose_in_robot_frame = ObsTerm(
            func=object_mdp.tracked_body_init_pose_in_robot_frame_se2, scale=1.0
        )
        self.grasp_ranking.obj_to_goal_pos_local = ObsTerm(
            func=object_mdp.tracked_body_to_goal_pos_local,
            params={"goal_term_name": "goal_pose"},
            noise=Unoise(n_min=-0.02, n_max=0.02),
            scale=1.0,
        )
        self.grasp_ranking.obj_to_goal_rot_local = ObsTerm(
            func=object_mdp.tracked_body_to_goal_rot_local,
            params={"goal_term_name": "goal_pose"},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            scale=1.0,
        )

        self.critic.obj_pose_in_robot_frame = ObsTerm(
            func=object_mdp.tracked_body_pose_in_robot_frame_se2, scale=1.0
        )
        self.critic.obj_to_goal_pos_local = ObsTerm(
            func=object_mdp.tracked_body_to_goal_pos_local,
            params={"goal_term_name": "goal_pose"},
            noise=Unoise(n_min=0.0, n_max=0.0),
        )
        self.critic.obj_to_goal_rot_local = ObsTerm(
            func=object_mdp.tracked_body_to_goal_rot_local,
            params={"goal_term_name": "goal_pose"},
            noise=Unoise(n_min=0.0, n_max=0.0),
        )
        self.critic.obj_lin_vel_in_body_frame = ObsTerm(
            func=object_mdp.tracked_body_lin_vel_in_body_frame, scale=2.0
        )
        self.critic.obj_ang_vel_in_body_frame = ObsTerm(
            func=object_mdp.tracked_body_ang_vel_in_body_frame, scale=0.25
        )
        self.critic.obj_physical_properties = ObsTerm(
            func=object_mdp.tracked_body_physical_properties,
            params={"ground_contact_body_names": GROUND_CONTACT_BODY_NAMES},
            scale=1.0,
        )

        self.reward_calculation.object_velocity = ObsTerm(
            func=object_mdp.tracked_body_velocity,
            history_length=2,
            flatten_history_dim=False,
        )
        self.object_idx.object_idx = ObsTerm(func=object_mdp.articulated_object_object_idx)
        self.com_estimation.obj_pose_in_robot_frame = ObsTerm(
            func=object_mdp.tracked_body_pose_in_robot_frame_se2, scale=1.0
        )


@configclass
class ArticulatedObjectEventCfg(EventCfg):
    """Reset the object articulation while retaining YAML-driven robot pre-grasps."""

    reset_object_and_robot = EventTerm(
        func=object_mdp.reset_articulated_object_and_robot_from_catalog_pose,
        mode="reset",
        params={
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        },
    )
    # Disable the inherited single-rigid-object randomizer. The articulation
    # events below perturb each link from its authored mass, without CoM edits.
    reset_object_physical_properties = None

    randomize_object_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("target_object"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "distribution": "uniform",
            # Scale inertia with mass, retaining each link's shape and local CoM.
            "recompute_inertia": True,
        },
    )
    randomize_ground_contact_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("target_object", body_names=WHEEL_CONTACT_BODY_NAMES),
            # Absolute coefficients centered on 0.7. The ground coefficient is
            # 1.0 with multiply combining, so only the object's wheels change.
            "static_friction_range": (0.6, 0.8),
            "dynamic_friction_range": (0.6, 0.8),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )

    # Do not construct a second material randomizer for wheel-only chairs: it
    # would consume extra random samples and its body selector would not match.
    randomize_rear_foot_material = None

    def __post_init__(self) -> None:
        super().__post_init__()
        from pxr import Usd, UsdPhysics

        asset_path = get_articulated_object_asset().asset_path
        stage = Usd.Stage.Open(asset_path)
        if stage is None:
            raise ValueError(f"Cannot inspect rear-foot bodies in '{asset_path}'.")
        has_rear_feet = any(
            prim.HasAPI(UsdPhysics.RigidBodyAPI)
            and re.fullmatch(REAR_FOOT_CONTACT_BODY_NAMES, prim.GetName())
            for prim in Usd.PrimRange(stage.GetDefaultPrim())
        )
        if has_rear_feet:
            self.randomize_rear_foot_material = EventTerm(
                func=mdp.randomize_rigid_body_material,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("target_object", body_names=REAR_FOOT_CONTACT_BODY_NAMES),
                    # Simulation ranges centered on the USD's 1.1 / 0.85;
                    # these are tunable assumptions, not measured carpet data.
                    # The authored "max" combine mode is retained, so contact
                    # with the 1.0-friction ground has a coefficient of at least 1.0.
                    "static_friction_range": (1.0, 1.2),
                    "dynamic_friction_range": (0.8, 0.9),
                    "restitution_range": (0.0, 0.0),
                    "num_buckets": 64,
                    "make_consistent": True,
                },
            )


@configclass
class ArticulatedObjectRewardsCfg(RewardsCfg):
    """Task rewards evaluated from the live upper-tracked-body-frame pose."""

    sparse_completion = RewTerm(
        func=object_mdp.tracked_body_sparse_completion_reward,
        weight=15.0,
        params={
            "goal_term_name": "goal_pose",
            "dist_error": 0.05,
            "angular_error": 5.0,
            "success_reward": 1.0,
        },
    )
    keypoint_pose_match_exp = RewTerm(
        func=object_mdp.tracked_body_pose_match_exp,
        weight=10.0,
        params={"goal_term_name": "goal_pose", "sigma": 1.0},
    )
    vel_toward_goal = RewTerm(
        func=object_mdp.tracked_body_velocity_toward_goal_exp,
        weight=1.0,
        params={
            "goal_term_name": "goal_pose",
            "sigma": 0.7071067812,
            "use_unit_vel": True,
            "use_xy": True,
        },
    )
    lin_vel_change_penalty = RewTerm(
        func=object_mdp.tracked_body_lin_vel_change_penalty,
        weight=2.0,
    )
    ang_vel_change_penalty = RewTerm(
        func=object_mdp.tracked_body_ang_vel_change_penalty,
        weight=2.0,
    )
    flat_orientation_l2 = RewTerm(
        func=object_mdp.tracked_body_flat_orientation_l2,
        weight=-10.0,
        params={"flat_threshold": 1.0e-3},
    )


@configclass
class ArticulatedObjectTerminationsCfg(TerminationsCfg):
    """Termination terms specific to the more expensive articulated-object task."""

    # Keep the equivalent protection disabled for the rigid-object task to
    # preserve its training throughput. Articulated objects are more prone to
    # unstable contacts, so reset an affected environment before it can poison
    # a rollout with exploding or non-finite robot/object state/action values.
    physics_explosion = DoneTerm(
        func=object_mdp.articulated_object_outlier_detected,
        params={"threshold": 1000.0},
    )


@configclass
class ArticulatedObjectEnvCfg(ManagerBasedRLEnvCfg):
    """Parallel training environment for the single selected articulated object."""

    scene: ArticulatedObjectSceneCfg = ArticulatedObjectSceneCfg(num_envs=4096, env_spacing=4.0)
    observations: ArticulatedObjectObservationsCfg = ArticulatedObjectObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: ArticulatedObjectEventCfg = ArticulatedObjectEventCfg()
    commands: ArticulatedObjectCommandsCfg = ArticulatedObjectCommandsCfg()
    rewards: ArticulatedObjectRewardsCfg = ArticulatedObjectRewardsCfg()
    terminations: ArticulatedObjectTerminationsCfg = ArticulatedObjectTerminationsCfg()

    def __post_init__(self) -> None:
        object_asset = get_articulated_object_asset()
        self.scene.target_object.spawn.usd_path = object_asset.asset_path
        self.commands.goal_pose.body_name = object_asset.tracked_body_name
        self.decimation = 4
        self.episode_length_s = 20.0
        self.viewer.eye = (8.0, 0.0, 5.0)
        self.sim.dt = 1 / 200
        self.sim.render_interval = self.decimation

        if getattr(self.sim, "physx", None) is not None:
            self.sim.physx.gpu_max_rigid_patch_count = 3_000_000
            self.sim.physx.gpu_found_lost_pairs_capacity = 4_194_304
            self.sim.physx.gpu_heap_capacity = 256 * 1024 * 1024
            self.sim.physx.gpu_temp_buffer_capacity = 64 * 1024 * 1024

        self.scene.robot = SPOT_ARM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.joint_drive.gains.stiffness = None
