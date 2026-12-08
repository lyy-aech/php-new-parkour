#!/bin/bash
# Reference-free closed-loop parkour course evaluation for distilled depth students.
# Example invocation:
#   env CHECKPOINT=/abs/path/to/model_10000.pt MODE=single_climb_76 bash wbt_training/training_runs/eval_parkour_course.sh
#
# Optional overrides:
#   MODE=single_step_35|single_climb_76|multi_course (default: single_climb_76)
#   SPEED_MODE=low|high (default: low)
#   NUM_ENVS=64 YAW_MAX_DEG=20 MAX_EPISODE_S=20 SEED=123 NO_LANE_STEER=0 OUTPUT=...
set -euo pipefail

export ENV_NAME="${ENV_NAME:-php}"
export PYTHONNOUSERSITE=1

source "$(dirname "${BASH_SOURCE[0]}")/setup_env.sh"
php_launcher_init
export HOLOSOMA_LOCAL_DIR="$PHP_REPO_ROOT/thirdparty/holosoma"
_EXTRA_PYPATHS=(
    "$PHP_REPO_ROOT"
    "$PHP_REPO_ROOT/thirdparty/holosoma/src/holosoma"
    "$PHP_REPO_ROOT/thirdparty/holosoma/src/holosoma_inference"
    "$PHP_REPO_ROOT/.runtime/IsaacLab/source/isaaclab"
    "$PHP_REPO_ROOT/.runtime/IsaacLab/source/isaaclab_assets"
    "$PHP_REPO_ROOT/.runtime/IsaacLab/source/isaaclab_tasks"
    "$PHP_REPO_ROOT/.runtime/IsaacLab/source/isaaclab_rl"
    "$PHP_REPO_ROOT/.runtime/IsaacLab/source/isaaclab_mimic"
)
_PYPATH_JOINED="$(IFS=:; echo "${_EXTRA_PYPATHS[*]}")"
export PYTHONPATH="$_PYPATH_JOINED${PYTHONPATH:+:$PYTHONPATH}"

CHECKPOINT="${CHECKPOINT:-}"
MODE="${MODE:-single_climb_76}"
SPEED_MODE="${SPEED_MODE:-low}"
NUM_ENVS="${NUM_ENVS:-64}"
YAW_MAX_DEG="${YAW_MAX_DEG:-20}"
MAX_EPISODE_S="${MAX_EPISODE_S:-}"
SEED="${SEED:-123}"
NO_LANE_STEER="${NO_LANE_STEER:-0}"
OUTPUT="${OUTPUT:-$PHP_REPO_ROOT/logs/eval_course_${MODE}_${SPEED_MODE}.json}"
RECORD_VIDEO="${RECORD_VIDEO:-}"

EXTRA_ARGS=()
if [[ -n "${YAW_DEG:-}" ]]; then
    EXTRA_ARGS+=(--yaw-deg "$YAW_DEG")
fi
if [[ -n "${LANE_ID:-}" ]]; then
    EXTRA_ARGS+=(--lane-id "$LANE_ID")
fi
if [[ -n "$MAX_EPISODE_S" ]]; then
    EXTRA_ARGS+=(--max-episode-s "$MAX_EPISODE_S")
fi
if [[ "$NO_LANE_STEER" == "1" || "$NO_LANE_STEER" == "true" || "$NO_LANE_STEER" == "True" ]]; then
    EXTRA_ARGS+=(--no-lane-steer)
fi
if [[ -n "$RECORD_VIDEO" ]]; then
    EXTRA_ARGS+=(--record-video "$RECORD_VIDEO")
fi

if [[ "${1:-}" == "--check" ]]; then
    echo "[check] ENV_NAME=$ENV_NAME HSSIM_PYTHON=$HSSIM_PYTHON"
    echo "[check] CHECKPOINT=${CHECKPOINT:-<not-set>} MODE=$MODE SPEED_MODE=$SPEED_MODE NUM_ENVS=$NUM_ENVS YAW_MAX_DEG=$YAW_MAX_DEG"
    echo "[check] OUTPUT=$OUTPUT"
    [[ -x "$HSSIM_PYTHON" ]] || php_error "HSSIM_PYTHON not found: $HSSIM_PYTHON"
    CUDA_VISIBLE_DEVICES="" "$HSSIM_PYTHON" - "$MODE" "$SPEED_MODE" "$NUM_ENVS" <<'PY'
import sys
from wbt_training.utils.parkour_course import build_parkour_course
from wbt_training.training_runs import eval_parkour_course

mode, speed_mode, num_envs = sys.argv[1], sys.argv[2], int(sys.argv[3])
course = build_parkour_course(mode, min(num_envs, 4), speed_mode=speed_mode)
print(f"[check] OK: mode={course.mode} speed={course.speed_mode} lanes={course.num_lanes} "
      f"obstacles/lane={len(course.lanes[0].obstacles)} goal_x0={course.lanes[0].goal_x:.2f}m "
      f"verts={len(course.mesh.vertices)} faces={len(course.mesh.faces)}")
PY
    exit 0
fi

[[ -n "$CHECKPOINT" && -f "$CHECKPOINT" ]] || php_error "CHECKPOINT is required and must exist: '$CHECKPOINT'"
php_positive_integer NUM_ENVS "$NUM_ENVS"

NGPUS=1
if [[ -n "${GPU_INDEX:-}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
fi
php_select_training_gpu
set +u
php_activate_sim
set -u
export PYTHONUNBUFFERED=1
echo "[course-eval] Conda ready; launching $MODE ($SPEED_MODE) on GPU ${CUDA_VISIBLE_DEVICES:-auto} (NUM_ENVS=$NUM_ENVS, CKPT=$CHECKPOINT)..."
exec "$HSSIM_PYTHON" -u -m wbt_training.training_runs.eval_parkour_course \
    --checkpoint "$CHECKPOINT" \
    --mode "$MODE" \
    --speed-mode "$SPEED_MODE" \
    --num-envs "$NUM_ENVS" \
    --yaw-max-deg "$YAW_MAX_DEG" \
    --seed "$SEED" \
    --headless True \
    --output "$OUTPUT" \
    "${EXTRA_ARGS[@]}" \
    "$@"
