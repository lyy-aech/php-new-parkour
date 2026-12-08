#!/usr/bin/env bash
# User-space installation following the pinned Holosoma recipe, using existing system build tools.
set -eo pipefail
PHP_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export ENV_NAME=${ENV_NAME:-php}
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=http.version
export GIT_CONFIG_VALUE_0=HTTP/1.1
[[ "$ENV_NAME" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
for tool in git curl cmake gcc g++; do
  command -v "$tool" >/dev/null || { echo "Missing system dependency: $tool" >&2; exit 1; }
done
git -C "$PHP_ROOT" submodule update --init --recursive
mkdir -p "$PHP_ROOT/logs/setup" "$PHP_ROOT/.cache/pip"
exec > >(tee -a "$PHP_ROOT/logs/setup/install.log") 2>&1
export PIP_CACHE_DIR="$PHP_ROOT/.cache/pip"
export PIP_CONSTRAINT="$PHP_ROOT/thirdparty/holosoma/scripts/constraints/isaacsim-5.1.txt"
PHP_CONDA_ROOT="$HOME/.holosoma_deps/miniconda3"
PHP_ENV="$PHP_CONDA_ROOT/envs/$ENV_NAME"
if [[ ! -x "$PHP_CONDA_ROOT/bin/conda" ]]; then
  mkdir -p "$HOME/.holosoma_deps"
  curl -fL --retry 3 https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
    -o "$PHP_ROOT/.cache/miniconda-installer.sh"
  bash "$PHP_ROOT/.cache/miniconda-installer.sh" -b -p "$PHP_CONDA_ROOT"
fi
if [[ ! -x "$PHP_ENV/bin/python" ]]; then
  "$PHP_CONDA_ROOT/bin/conda" create -y --prefix "$PHP_ENV" python=3.11 \
    --override-channels -c conda-forge
fi
source "$PHP_CONDA_ROOT/bin/activate" "$ENV_NAME"
conda env config vars set --prefix "$PHP_ENV" PYTHONNOUSERSITE=1
conda install --override-channels -c conda-forge -y ffmpeg libiconv libglu packaging=23.0
python -m pip install --upgrade pip wheel
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install pyperclip
python -m pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
PHP_ISAACLAB="$PHP_ROOT/.runtime/IsaacLab"
if [[ ! -d "$PHP_ISAACLAB/.git" ]]; then
  mkdir -p "$PHP_ROOT/.runtime"
  git clone --depth 1 --branch v2.3.0 https://github.com/isaac-sim/IsaacLab.git "$PHP_ISAACLAB"
fi
[[ "$(git -C "$PHP_ISAACLAB" describe --tags --exact-match HEAD)" == v2.3.0 ]] || {
  echo 'IsaacLab must remain at v2.3.0.' >&2; exit 1;
}
python -m pip install 'setuptools<81'
export PIP_BUILD_CONSTRAINT="$PHP_ROOT/thirdparty/holosoma/scripts/constraints/isaacsim-5.1.txt"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
export OMNI_KIT_ACCEPT_EULA=YES
# Same dependency correction as the pinned official setup script, in this project's own clone.
sed -i 's/flatdict==4.0.1/flatdict==4.1.0/' "$PHP_ISAACLAB/source/isaaclab/setup.py"
(cd "$PHP_ISAACLAB" && bash isaaclab.sh --install)
unset PIP_BUILD_CONSTRAINT
python -m pip install -e "$PHP_ROOT/thirdparty/holosoma/src/holosoma[unitree,booster]" \
  'PyYAML==6.0.2' 'pyngrok==7.4.1'
python -m pip install -e "$PHP_ROOT" 'wandb>=0.21.1' tensorboard
python -m pip freeze > "$PHP_ROOT/logs/setup/requirements-frozen.txt"
python - <<'PY'
import importlib.metadata as metadata
import json, sys
print(json.dumps({'python': sys.version, 'packages': {
    name: metadata.version(name) for name in ('torch', 'isaacsim', 'holosoma', 'tensorboard')
}}, indent=2))
PY
for skill in locomotion low-step high-step low-climb-76 high-climb-76; do
  python "$PHP_ROOT/scripts/download_assets.py" "motions-$skill" \
    --destination "$PHP_ROOT/data/motions-$skill"
done
echo 'Installation and dataset verification finished. No training was started.'
