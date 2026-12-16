#!/usr/bin/env bash
# Collect one comparable set of grasp-ranking videos for four target-pose sets.
#
# Usage:
#   ./scripts/rsl_rl/collect_grasp_ranking_videos.sh chair1 --headless
#   ./scripts/rsl_rl/collect_grasp_ranking_videos.sh --articulated movi-nester --headless
#
# Run this from an Isaac Lab-enabled shell. Additional arguments are forwarded
# to the selected evaluator (for example: --device cuda:0).

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: collect_grasp_ranking_videos.sh [--articulated] <object-category> [extra evaluator arguments]

Runs the rigid or articulated-object evaluator with one environment per run. Each run
uses a distinct seed, yielding one reproducible target-pose set that is shared
by all evaluation modes. Bucket categories use two grasp poses; all other
categories use three. With --articulated, the evaluator reads the candidate
count and tracked body from the single active object in pre_grasping.yaml.
The category labels checkpoint directories; it does not select a USD asset.
Each target set saves videos plus a CSV of rollout statistics and a text log.

Environment overrides:
  PYTHON_BIN       Python executable to use (default: python)
  BASE_SEED        Seed for target-pose set 1 (default: 3401)
  VIDEO_LENGTH     Frames per exported video (default: 750)
  VIDEO_FPS        Video frame rate (default: 30)
  ROLLOUT_STEPS    Evaluation horizon per mode (default: 750)
  NUM_TARGET_SETS  Number of target-pose sets (default: 4)
  VIDEO_DIR        Output directory (default: ./logs/videos)
  RESULTS_DIR      CSV and text-log directory (default: <VIDEO_DIR>/statistics)
  NUM_GRASP_POSES  Optional candidate-count override (articulated default: YAML)

Example:
  VIDEO_LENGTH=300 ./scripts/rsl_rl/collect_grasp_ranking_videos.sh chair1 --headless
  ./scripts/rsl_rl/collect_grasp_ranking_videos.sh --articulated movi-nester --headless
  # Explicit paths to checkpoints from older runs are forwarded to the evaluator:
  ./scripts/rsl_rl/collect_grasp_ranking_videos.sh --articulated movi-nester \
    --checkpoint /path/to/ranking.pt --baseline_checkpoints /path/to/pose-1.pt --headless
EOF
}

articulated=false
if [[ "${1:-}" == "--articulated" ]]; then
    articulated=true
    shift
fi
if [[ $# -eq 0 || "$1" == "-h" || "$1" == "--help" ]]; then
    usage
    exit 0
fi

object_category="$1"
shift
extra_args=()
for arg in "$@"; do
    if [[ "${arg}" == "--articulated" ]]; then
        articulated=true
    else
        extra_args+=("${arg}")
    fi
done

if ${articulated}; then
    evaluator="scripts/rsl_rl/grasp_ranking_eval_articulated_object.py"
    eval_task="Grasp-Ranking-Articulated-Object-EVAL"
    num_grasp_poses="${NUM_GRASP_POSES:-}"
else
    evaluator="scripts/rsl_rl/grasp_ranking_eval.py"
    eval_task="Grasp-Ranking-EVAL"
    case "${object_category,,}" in
        bucket*) num_grasp_poses="${NUM_GRASP_POSES:-2}" ;;
        *) num_grasp_poses="${NUM_GRASP_POSES:-3}" ;;
    esac
fi
grasp_args=()
if [[ -n "${num_grasp_poses}" ]]; then
    if ! [[ "${num_grasp_poses}" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: NUM_GRASP_POSES must be a positive integer." >&2
        exit 1
    fi
    grasp_args=(--num_grasp_poses "${num_grasp_poses}")
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/../.." && pwd)"
video_dir="${VIDEO_DIR:-${project_root}/logs/videos}"
if [[ "${video_dir}" != /* ]]; then
    video_dir="${project_root}/${video_dir}"
fi
results_dir="${RESULTS_DIR:-${video_dir}/statistics}"
if [[ "${results_dir}" != /* ]]; then
    results_dir="${project_root}/${results_dir}"
fi
python_bin="${PYTHON_BIN:-python}"
base_seed="${BASE_SEED:-3401}"
video_length="${VIDEO_LENGTH:-750}"
video_fps="${VIDEO_FPS:-30}"
rollout_steps="${ROLLOUT_STEPS:-750}"
num_target_sets="${NUM_TARGET_SETS:-4}"

if ! command -v "${python_bin}" >/dev/null 2>&1; then
    echo "Error: Python executable '${python_bin}' was not found. Activate the Isaac Lab environment or set PYTHON_BIN." >&2
    exit 1
fi

if ! [[ "${base_seed}" =~ ^[0-9]+$ && "${video_length}" =~ ^[1-9][0-9]*$ && "${video_fps}" =~ ^[1-9][0-9]*$ && "${rollout_steps}" =~ ^[1-9][0-9]*$ && "${num_target_sets}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: BASE_SEED must be non-negative and VIDEO_LENGTH, VIDEO_FPS, ROLLOUT_STEPS, and NUM_TARGET_SETS must be positive integers." >&2
    exit 1
fi

mkdir -p "${video_dir}" "${results_dir}"
cd "${project_root}"
object_label="${object_category//[^[:alnum:]_-]/_}"

for ((target_set_id = 1; target_set_id <= num_target_sets; target_set_id++)); do
    run_seed=$((base_seed + target_set_id - 1))
    echo "[INFO] Target-pose set ${target_set_id}/${num_target_sets}: object=${object_category}, seed=${run_seed}, grasp_poses=${num_grasp_poses:-YAML}"
    result_prefix="${results_dir}/${object_label}-target-set-$(printf '%02d' "${target_set_id}")"

    "${python_bin}" "${evaluator}" \
        "${extra_args[@]}" \
        --task "${eval_task}" \
        --object_name "${object_category}" \
        --target_set_id "${target_set_id}" \
        --seed "${run_seed}" \
        --num_envs 1 \
        "${grasp_args[@]}" \
        --rollout_steps "${rollout_steps}" \
        --video \
        --video_length "${video_length}" \
        --video_fps "${video_fps}" \
        --video_folder "${video_dir}" \
        --results_file "${result_prefix}.csv" 2>&1 | tee "${result_prefix}.log"
done

echo "[INFO] Completed ${num_target_sets} target-pose sets. Videos are in ${video_dir}."
echo "[INFO] CSV statistics and evaluator logs are in ${results_dir}."
