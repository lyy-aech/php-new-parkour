#!/bin/bash
# In-distribution 5-skill per-skill IsaacSim evaluation for distilled depth students.
# Example invocation:
#   env CHECKPOINT=/abs/path/to/model_10000.pt bash wbt_training/training_runs/eval_student_per_skill.sh
#
# Optional overrides:
#   REGISTRY=... NUM_ENVS=64 MAX_EVAL_STEPS=1500 NUM_VARIANTS=3 YAW_NOISE_RAD=0.35
#   DISABLE_DR=0 DISABLE_OBS_NOISE=0 RAW_TERRAIN=0 OUTPUT=...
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
REGISTRY="${REGISTRY:-}"
NUM_ENVS="${NUM_ENVS:-64}"
MAX_EVAL_STEPS="${MAX_EVAL_STEPS:-1500}"
NUM_VARIANTS="${NUM_VARIANTS:-3}"
SEED="${SEED:-123}"
YAW_NOISE_RAD="${YAW_NOISE_RAD:-0.35}"
DISABLE_DR="${DISABLE_DR:-0}"
DISABLE_OBS_NOISE="${DISABLE_OBS_NOISE:-0}"
RAW_TERRAIN="${RAW_TERRAIN:-0}"
OUTPUT="${OUTPUT:-$PHP_REPO_ROOT/logs/eval_student_per_skill.json}"
RECORD_VIDEO="${RECORD_VIDEO:-}"

[[ -n "$CHECKPOINT" && -f "$CHECKPOINT" ]] || php_error "CHECKPOINT is required and must exist: '$CHECKPOINT'"
php_positive_integer NUM_ENVS "$NUM_ENVS"
php_positive_integer MAX_EVAL_STEPS "$MAX_EVAL_STEPS"
php_positive_integer NUM_VARIANTS "$NUM_VARIANTS"

EXTRA_ARGS=()
if [[ -n "$REGISTRY" ]]; then
    EXTRA_ARGS+=(--registry "$REGISTRY")
fi
if [[ "$DISABLE_DR" == "1" || "$DISABLE_DR" == "true" || "$DISABLE_DR" == "True" ]]; then
    EXTRA_ARGS+=(--disable-dr)
fi
if [[ "$DISABLE_OBS_NOISE" == "1" || "$DISABLE_OBS_NOISE" == "true" || "$DISABLE_OBS_NOISE" == "True" ]]; then
    EXTRA_ARGS+=(--disable-obs-noise)
fi
if [[ "$RAW_TERRAIN" == "1" || "$RAW_TERRAIN" == "true" || "$RAW_TERRAIN" == "True" ]]; then
    EXTRA_ARGS+=(--raw-terrain)
fi
if [[ -n "$RECORD_VIDEO" ]]; then
    EXTRA_ARGS+=(--record-video "$RECORD_VIDEO")
fi

NGPUS=1
if [[ -n "${GPU_INDEX:-}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
fi
php_select_training_gpu
set +u
php_activate_sim
set -u
export PYTHONUNBUFFERED=1
echo "[student-eval] Conda ready; launching 5-skill per-skill eval on GPU ${CUDA_VISIBLE_DEVICES:-auto} (NUM_ENVS=$NUM_ENVS, CKPT=$CHECKPOINT)..."
exec "$HSSIM_PYTHON" -u -m wbt_training.training_runs.eval_student_per_skill \
    --checkpoint "$CHECKPOINT" \
    --num-envs "$NUM_ENVS" \
    --max-eval-steps "$MAX_EVAL_STEPS" \
    --num-variants "$NUM_VARIANTS" \
    --seed "$SEED" \
    --yaw-noise-rad "$YAW_NOISE_RAD" \
    --headless True \
    --output "$OUTPUT" \
    "${EXTRA_ARGS[@]}" \
    "$@"
