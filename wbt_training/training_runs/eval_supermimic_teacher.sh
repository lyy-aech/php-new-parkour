#!/bin/bash
# Gate 3: Zero-shot IsaacSim Sim2Sim evaluation of a SuperMimic v6 terrain-field teacher.
# Example invocation:
#   bash wbt_training/training_runs/eval_supermimic_teacher.sh
#
# Optional overrides:
#   CHECKPOINT=/abs/path/to/ckpt_080000.pt
#   REGISTRY=file:///.../motions-low-step,file:///.../motions-high-step,...
#   NUM_ENVS=64 MAX_EVAL_STEPS=1500 NUM_VARIANTS=3 DISABLE_DR=0 OUTPUT=...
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

CHECKPOINT="${CHECKPOINT:-$PHP_REPO_ROOT/weights/teacher_30000.pt}"
REGISTRY="${REGISTRY:-file://$PHP_REPO_ROOT/data/motions-locomotion,file://$PHP_REPO_ROOT/data/motions-low-step,file://$PHP_REPO_ROOT/data/motions-high-step,file://$PHP_REPO_ROOT/data/motions-low-climb-76,file://$PHP_REPO_ROOT/data/motions-high-climb-76}"
NUM_ENVS="${NUM_ENVS:-64}"
MAX_EVAL_STEPS="${MAX_EVAL_STEPS:-1500}"
NUM_VARIANTS="${NUM_VARIANTS:-3}"
SEED="${SEED:-123}"
DISABLE_DR="${DISABLE_DR:-0}"
RAW_TERRAIN="${RAW_TERRAIN:-0}"
YAW_NOISE_RAD="${YAW_NOISE_RAD-0.35}"
OUTPUT="${OUTPUT:-$PHP_REPO_ROOT/logs/gate3_supermimic_sim2sim.json}"
RECORD_VIDEO="${RECORD_VIDEO:-}"

[[ -f "$CHECKPOINT" ]] || php_error "CHECKPOINT not found: $CHECKPOINT"
php_positive_integer NUM_ENVS "$NUM_ENVS"
php_positive_integer MAX_EVAL_STEPS "$MAX_EVAL_STEPS"
php_positive_integer NUM_VARIANTS "$NUM_VARIANTS"

EXTRA_ARGS=()
if [[ "$DISABLE_DR" == "1" || "$DISABLE_DR" == "true" || "$DISABLE_DR" == "True" ]]; then
    EXTRA_ARGS+=(--disable-dr)
fi
if [[ "$RAW_TERRAIN" == "1" || "$RAW_TERRAIN" == "true" || "$RAW_TERRAIN" == "True" ]]; then
    EXTRA_ARGS+=(--raw-terrain)
elif [[ -n "$YAW_NOISE_RAD" ]]; then
    EXTRA_ARGS+=(--yaw-noise-rad "$YAW_NOISE_RAD")
fi
if [[ -n "$RECORD_VIDEO" ]]; then
    EXTRA_ARGS+=(--record-video "$RECORD_VIDEO")
fi

if [[ "${1:-}" == "--check" ]]; then
    echo "[check] ENV_NAME=$ENV_NAME HSSIM_PYTHON=$HSSIM_PYTHON"
    echo "[check] CHECKPOINT=$CHECKPOINT"
    echo "[check] REGISTRY=$REGISTRY"
    echo "[check] NUM_ENVS=$NUM_ENVS MAX_EVAL_STEPS=$MAX_EVAL_STEPS NUM_VARIANTS=$NUM_VARIANTS DISABLE_DR=$DISABLE_DR RAW_TERRAIN=$RAW_TERRAIN YAW_NOISE_RAD=${YAW_NOISE_RAD:-legacy_pi}"
    echo "[check] OUTPUT=$OUTPUT"
    [[ -x "$HSSIM_PYTHON" ]] || php_error "HSSIM_PYTHON not found or not executable: $HSSIM_PYTHON"
    CUDA_VISIBLE_DEVICES="" "$HSSIM_PYTHON" - "$CHECKPOINT" "$REGISTRY" <<'PY'
import sys
import torch
import holosoma
import isaaclab
from wbt_training.training_runs import eval_supermimic_teacher
from wbt_training.utils.registry import RegistryResolver
from wbt_training.utils.supermimic_teacher import load_supermimic_v6_checkpoint

ckpt_path, registry_str = sys.argv[1], sys.argv[2]
registries = RegistryResolver().resolve(registry_str)
policy, cfg = load_supermimic_v6_checkpoint(ckpt_path, "cpu")
print(
    f"[check] OK: torch={torch.__version__}, holosoma={holosoma.__file__}, "
    f"isaaclab={isaaclab.__file__}, skills={cfg.get('skills')}, "
    f"registries={[r.directory.name for r in registries]}"
)
PY
    exit 0
fi

NGPUS=1
if [[ -n "${GPU_INDEX:-}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
fi
php_select_training_gpu
set +u
php_activate_sim
set -u
echo "[gate3] Conda ready; launching eval_supermimic_teacher on GPU ${CUDA_VISIBLE_DEVICES:-auto} (importing torch/holosoma)..."
exec "$HSSIM_PYTHON" -u -m wbt_training.training_runs.eval_supermimic_teacher \
    --checkpoint "$CHECKPOINT" \
    --registry "$REGISTRY" \
    --num-envs "$NUM_ENVS" \
    --max-eval-steps "$MAX_EVAL_STEPS" \
    --num-variants "$NUM_VARIANTS" \
    --seed "$SEED" \
    --headless True \
    --output "$OUTPUT" \
    "${EXTRA_ARGS[@]}" \
    "$@"
