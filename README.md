Some useful commands:



## Chair pulling: MPC or ReLIC

`zero_agent_spot.py` keeps the existing AprilTag approach, arm positioning, and
gripper-closing sequence. Without a flag it uses the existing Spot MPC pull loop:

```bash
python3 scripts/zero_agent_spot.py --hostname 192.168.80.3
```

To switch to ReLIC **after grasping**, without simulation, a bridge, or logging:

```bash
python3 scripts/zero_agent_spot.py --hostname 192.168.80.3 --use-relic --steps 500
```

This commands backward velocity `-0.2 m/s` for approximately five seconds of
100 Hz ReLIC updates. The default is 100 updates (about one second in ReLIC mode).
The existing gripper-closing wait is retained; it is not a grasp-success check.
ReLIC holds the measured arm/gripper positions with joint PD control, rather than
preserving the SDK's gripper-force controller. Check grasp retention and use an
external E-stop. ReLIC mode stops joint streaming, releases the gripper, waits
for arm stow, runs SDK self-right, and requests power-off on completion, Ctrl-C,
or error. Recovery is skipped when powered off or E-stopped; power-off is still
attempted if recovery fails. MPC mode retains its existing powered-on end state.

To train Grasp-TAGS, run from the repository root. In
[pre_grasping.yaml](source/SuperQ_ALORE/SuperQ_ALORE/assets/objects/pre_grasping.yaml),
uncomment one complete object block, including its candidate grasp poses, and
comment out the other objects. The catalog retains multiple object definitions
for extensibility; training uses one object at a time.

```bash
python scripts/rsl_rl/train.py \
  --task Template-Superq-Alore-v0 \
  --agent rsl_rl_grasp_ranking_cfg_entry_point \
  --num_envs 4096 --headless
```

This trains the shared PPO policy across the selected object's grasps, then
distills the critic into the grasp utility network. Omitting `--agent` runs
standard PPO without grasp-utility distillation.

For articulated-object training, uncomment exactly one complete object block in
[pre_grasping.yaml](source/SuperQ_ALORE/SuperQ_ALORE/assets/objects/pre_grasping.yaml).
Its `asset_path` selects the USD; `tracked_body_name` selects the physics link
used for observations, rewards, goals, success checks, and grasp ranking. The
model files now live in `assets/objects/articulated-object/`. QiVi uses `frame`;
Movi Nester uses `chassis`. New models can name any upper/body link to track.
The initial link offset and orientation are read from the selected USD.

```yaml
chair_articulated-2:
  asset_path: "source/SuperQ_ALORE/SuperQ_ALORE/assets/objects/articulated-object/movi_nester.usda"
  tracked_body_name: "chassis"
  poses:
    # Keep the robot pre-grasp poses here.
```

Train a shared policy and distilled grasp-utility network across the enabled
candidate poses:

```bash
python scripts/rsl_rl/train.py \
  --task Template-Superq-Alore-Articulated-Object-v0 \
  --agent rsl_rl_grasp_ranking_cfg_entry_point \
  --num_envs 4096 --headless
```

Omit `--agent` for standard PPO. To train each fixed-grasp baseline, enable only
that grasp during its training run; restore the full candidate list in the
same order before comparison. Lateral command clipping is ±0.3 m/s for an
articulated target and zero for a rigid target, in both training and playback.

Articulated training now randomizes physics at each episode reset, for both PPO
and grasp-ranking policies. Edit `ArticulatedObjectEventCfg` in
`articulated_object_env_cfg.py` to change these ranges:

- `randomize_object_mass.mass_distribution_params`: `(0.9, 1.1)` scales each
  component's original USD mass independently. Inertia is scaled consistently;
  every reset starts from the original values, so changes do not accumulate.
- `randomize_ground_contact_material`: static/dynamic friction ranges are
  `(0.6, 0.8)`, with dynamic friction constrained to be no greater than static.
  Only collision shapes on `GROUND_CONTACT_BODY_NAMES = "wheel_.*"` are changed.
  Update that expression for future objects with feet or pads. Upper-body
  contact materials are preserved; the ground remains at coefficient 1.0 with
  multiply combining. Sixty-four material buckets are reused across resets.

There is no per-link CoM randomization. Different component masses naturally
change the combined object CoM. The critic receives the actual total mass and
mean wheel static/dynamic friction, retaining its existing three input values.
The articulated grasp-ranking EVAL/PLAY tasks use these same mass and friction
distributions. They sample once per environment at startup, retaining that
sample through rollout resets so all policies face the same physical properties.
A new evaluator run samples a fresh set; `--seed` makes the sampling reproducible.

New default experiment folders are `Grasp_Ranking_ArticulatedObject` for the
shared policy and `SuperQ_ALORE_ArticulatedObject` for PPO. Existing checkpoint
files can be loaded with explicit paths; no weight conversion is required.
The former `Articulated-Chair` task IDs remain aliases for launch commands,
while Python modules/classes use `articulated_object` / `ArticulatedObject`.

Evaluate ranked and random grasp selection with the shared policy, followed by
one fixed-grasp PPO checkpoint per candidate, using identical per-env goals:

```bash
python scripts/rsl_rl/grasp_ranking_eval_articulated_object.py \
  --checkpoint /path/to/ranking/model_7999.pt \
  --baseline_checkpoints /path/to/pose-1/model_7999.pt \
  --num_envs 20 --seed 42 --headless \
  --results_file logs/articulated-evaluation.csv
```

The example supplies one baseline; supply one path per active candidate, in
YAML order. The ranking checkpoint must contain a distilled return agent.
`--num_grasp_poses` defaults to all active candidates and can select a smaller
prefix. The default task is `Grasp-Ranking-Articulated-Object-EVAL`.
`--object_name` labels checkpoint folders and videos; it does not select an asset
and defaults to the active YAML object ID.

Without explicit checkpoints, ranking defaults to
`logs/rsl_rl/Grasp_Ranking_ArticulatedObject/<object_name>/model_7999.pt` and
baselines to
`logs/rsl_rl/SuperQ_ALORE_ArticulatedObject/<object_name>-grasp-pose-N/model_7999.pt`.
Use `--checkpoint_filename`, `--experiment_name`/`--load_run`, or
`--baseline_experiment_name` to change these defaults. For older chair runs,
use explicit paths or the previous experiment-folder names. Keep `asset_path`
in YAML pointed at the new `articulated-object/` directory.

Collect four reproducible target sets, each shared by every comparison mode:

```bash
# Existing rigid-object collection:
./scripts/rsl_rl/collect_grasp_ranking_videos.sh chair-1 --headless

# Articulated-object collection (the category labels the checkpoint folders):
./scripts/rsl_rl/collect_grasp_ranking_videos.sh --articulated chair_articulated-2 \
  --checkpoint /path/to/ranking/model_7999.pt \
  --baseline_checkpoints /path/to/pose-1/model_7999.pt --headless
```

With `--articulated`, the collector invokes the articulated evaluator and uses
the active YAML candidate count, including one-, two-, or three-grasp models.
Rigid categories retain their existing defaults: two for buckets, three for
other categories. `NUM_GRASP_POSES` can override the collector's default.
`NUM_TARGET_SETS`, `BASE_SEED`, `VIDEO_DIR`, `RESULTS_DIR`, `VIDEO_LENGTH`,
`VIDEO_FPS`, `ROLLOUT_STEPS`, and `PYTHON_BIN` remain configurable; use `--help`.

Videos default to `logs/videos/`. Each target set also produces a `.csv` and a
`.log` in `logs/videos/statistics/`. Both evaluators accept `--results_file` and
write the same CSV columns, including `success_rate`, `object_to_goal_dist`
(m), `object_to_goal_yaw_diff` (rad), and `keypoint_angle_error_degree` (deg).
For articulated objects these use the selected body: the legacy keypoint-angle
column is its planar yaw error, also reported explicitly as
`tracked_body_angle_error_degree`, rather than a whole-mesh keypoint fit.
`tracked_body_name`, grasp selection, seed, target set, and actual rollout steps
are recorded as well. The global `ENABLE_OBJECT_SLIDE_OFF` near the top of
`scripts/rsl_rl/grasp_ranking_eval_articulated_object.py` defaults to `False` for
experiments without grasp-loss termination; `object_slide_off_rate` is then zero
because the check is skipped. Set it to `True` to check `object_slide_off()` after
every step using the training contact threshold and 1.5-second startup window.
On the first slip, that environment counts as a failure and its pose errors are
saved immediately; later states cannot change its result. Finished environments
receive zero policy commands while the others continue. The current comparison
ends early when all environments finish, including its video; the next policy
comparison still runs. Console and CSV results include `object_slide_off_rate`.
Physics resets also count as failures, and their reset states are excluded from
articulated pose-error means; `physics_failure_rate` remains a separate column.
If every environment has a physics failure, pose-error means are `nan`.

The evaluation horizon defaults to 750 control steps, with earlier termination
on failure for articulated objects. `--video_length` saves only a prefix while
metrics use each environment's first failure or the horizon. Set `--vy_limit 0` when
evaluating an older articulated policy trained without lateral commands.

Files to review manually: `pre_grasping.yaml`, `articulated_object_env_cfg.py`,
`assets/articulated_object.py`, `mdp/commands/articulated_object_goal_pose_command.py`,
`grasp_ranking_eval_articulated_object.py`, and `collect_grasp_ranking_videos.sh`.


To start a `zero_agent`:
```bash
python3 ./scripts/zero_agent.py --task Template-Superq-Alore-v0 --num_envs 20

```






# Set of the Project
Everything in README(old).md is deployed, except the Omniverse setup. (The IDE setup may not
be 100% successful though, because it seems that isaacsim can be detected by VScode, but isaaclab cannot)

# Deployment of low-level controller
In your terminal, run 
```bash
python3 ./scripts/zero_agent.py --task Template-Superq-Alore-v0 --num_envs 20
```

Then, you should observe the robot moving forward with a constant speed. 

You can set up the attributes in "./scripts/zero_agent.py". 

# Run the joint-teleoperation

Use the keyboard teleoperation script to command Spot arm joints (and optionally base motion).

```bash
# If Isaac Lab is available in your current Python environment:
python scripts/windows_joint_teleoperation.py --task Joint-Teleoperation --num_envs 1

