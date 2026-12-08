#!/bin/bash
# Stage 2A: Single-GPU depth student distillation from one universal 5-skill SuperMimic v6 teacher.
# Uses exp:g1-wbt-terrain-warp-distill-supermimic (D435i Warp 58x87 depth + DAgger + residual-gated PPO
# + paper-aligned +-20 deg obstacle yaw noise).
#
# Example invocation:
#   env TEACHER_CHECKPOINT=/abs/path/to/5skills/last.pt bash wbt_training/training_runs/run_supermimic_distill.sh
#
# Optional overrides:
#   EXP_PRESET=exp:g1-wbt-terrain-warp-distill-supermimic
#   REGISTRY=file:///.../motions-locomotion,file:///.../motions-low-step,...
#   NUM_ENVS=2048 ITERATIONS=20000 WARMUP_STEPS=0 LOGGER=disabled NGPUS=1
set -euo pipefail

export ENV_NAME="${ENV_NAME:-php}"
export PYTHONNOUSERSITE=1
LOGGER="${LOGGER:-disabled}"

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

EXP_PRESET="${EXP_PRESET:-exp:g1-wbt-terrain-warp-distill-supermimic}"
TEACHER_CHECKPOINT="${TEACHER_CHECKPOINT:-}"
REGISTRY="${REGISTRY:-file://$PHP_REPO_ROOT/data/motions-locomotion,file://$PHP_REPO_ROOT/data/motions-low-step,file://$PHP_REPO_ROOT/data/motions-high-step,file://$PHP_REPO_ROOT/data/motions-low-climb-76,file://$PHP_REPO_ROOT/data/motions-high-climb-76}"
NUM_ENVS="${NUM_ENVS:-2048}"
ITERATIONS="${ITERATIONS:-20000}"
WARMUP_STEPS="${WARMUP_STEPS:-0}"
NGPUS="${NGPUS:-1}"

php_positive_integer NUM_ENVS "$NUM_ENVS"
php_positive_integer ITERATIONS "$ITERATIONS"
php_positive_integer NGPUS "$NGPUS"
[[ "$WARMUP_STEPS" =~ ^(0|[1-9][0-9]*)$ ]] || php_error "WARMUP_STEPS must be nonnegative (got '$WARMUP_STEPS')"

if [[ "${1:-}" == "--check" ]]; then
    echo "[check] ENV_NAME=$ENV_NAME HSSIM_PYTHON=$HSSIM_PYTHON"
    echo "[check] EXP_PRESET=$EXP_PRESET NGPUS=$NGPUS NUM_ENVS=$NUM_ENVS ITERATIONS=$ITERATIONS LOGGER=$LOGGER"
    echo "[check] TEACHER_CHECKPOINT=${TEACHER_CHECKPOINT:-<not-set>}"
    echo "[check] REGISTRY=$REGISTRY"
    [[ -x "$HSSIM_PYTHON" ]] || php_error "HSSIM_PYTHON not found: $HSSIM_PYTHON"
    CUDA_VISIBLE_DEVICES="" "$HSSIM_PYTHON" - "$TEACHER_CHECKPOINT" "$REGISTRY" <<'PY'
import json
import sys
from wbt_training.config_values.experiment import g1_wbt_terrain_warp_distill_supermimic
from wbt_training.utils.registry import RegistryResolver
from wbt_training.utils.supermimic_teacher import load_supermimic_v6_checkpoint

ckpt_path, registry_str = sys.argv[1], sys.argv[2]
registries = RegistryResolver().resolve(registry_str)
kw = json.loads(g1_wbt_terrain_warp_distill_supermimic.training.preprocess_hook_kwargs)
skills = None
if ckpt_path:
    _, cfg = load_supermimic_v6_checkpoint(ckpt_path, "cpu")
    skills = cfg.get("skills")
print(f"[check] OK: registries={[r.directory.name for r in registries]}, preprocess={kw}, teacher_skills={skills}")
PY
    exit 0
fi

[[ -n "$TEACHER_CHECKPOINT" && -f "$TEACHER_CHECKPOINT" ]] || php_error "TEACHER_CHECKPOINT is required and must exist: '$TEACHER_CHECKPOINT'"

php_training_command
if [[ -n "${GPU_INDEX:-}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
fi
php_select_training_gpu
set +u
php_activate_sim
set -u
export PYTHONUNBUFFERED=1
echo "[stage2a] Conda ready; launching $EXP_PRESET on GPU ${CUDA_VISIBLE_DEVICES:-auto} (NUM_ENVS=$NUM_ENVS, ITERATIONS=$ITERATIONS, TEACHER=$TEACHER_CHECKPOINT)..."
exec "${TRAIN_COMMAND[@]}" -m wbt_training.train_agent \
    "$EXP_PRESET" simulator:isaacsim \
    --training.headless True \
    --training.num-envs "$NUM_ENVS" \
    --training.registry-name "$REGISTRY" \
    --training.teacher-checkpoint "$TEACHER_CHECKPOINT" \
    --algo.config.num-learning-iterations "$ITERATIONS" \
    --algo.config.distillation-warmup-steps "$WARMUP_STEPS" \
    "${LOGGER_ARGS[@]}" --logger.video.enabled False \
    "$@"
