#!/usr/bin/env bash
# Install the CUDA stack used on the RTX 5070, under the current Linux user.
set -euo pipefail

requirements="$(cd "$(dirname "${BASH_SOURCE[0]}")/../environment" && pwd)/requirements-wsl.txt"
prefix="${PHYSICAL_AI_ENV:-$HOME/.local/share/physical-ai-practice-2}"
mkdir -p "$prefix"
cd "$prefix"
export UV_CACHE_DIR="$prefix/uv-cache" UV_PYTHON_INSTALL_DIR="$prefix/python"

if [[ ! -x ./uv ]]; then
    curl --fail --location --retry 3 --output uv.tar.gz \
        https://github.com/astral-sh/uv/releases/download/0.13.13/uv-x86_64-unknown-linux-gnu.tar.gz
    tar --strip-components=1 -xf uv.tar.gz uv-x86_64-unknown-linux-gnu/uv
fi

if [[ ! -x venv/bin/python ]]; then
    ./uv venv --python 3.11.18 --managed-python --seed venv
fi
./uv pip sync --python venv/bin/python "$requirements"

# Fetch the Panda assets at the exact revision required by Playground.
menagerie_commit=1b86ece576591213e2b666ebf59508454200ca97
if [[ ! -d menagerie/.git ]]; then
    git init --quiet menagerie
    git -C menagerie remote add origin https://github.com/google-deepmind/mujoco_menagerie.git
fi
if [[ "$(git -C menagerie rev-parse --verify HEAD 2>/dev/null || true)" != "$menagerie_commit" ]]; then
    git -C menagerie sparse-checkout init --cone
    git -C menagerie sparse-checkout set franka_emika_panda
    git -C menagerie fetch --depth=1 --filter=blob:none origin "$menagerie_commit"
    git -C menagerie checkout --detach FETCH_HEAD
fi
third_party="$(venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/mujoco_playground/external_deps"
mkdir -p "$third_party"
if [[ ! -e "$third_party/mujoco_menagerie" ]]; then
    ln -s "$prefix/menagerie" "$third_party/mujoco_menagerie"
fi

export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
venv/bin/python - <<'PY'
import jax
import torch
from mujoco_playground import registry
from rsl_rl.runners import OnPolicyRunner

print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda").item())
gpu = jax.devices("cuda")[0]
print(gpu, jax.device_put(jax.numpy.arange(4), gpu).sum().block_until_ready())
env = registry.load("PandaPickCube")
print("PandaPickCube", env.action_size, env.observation_size)
PY
