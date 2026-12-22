#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
project="$PWD"

test -f liftrand_eef_delta.hdf5 || { echo "Copy liftrand_eef_delta.hdf5 here first."; exit 1; }
test -f checkpoint.pt || { echo "Copy the Colab 11750 checkpoint here as checkpoint.pt."; exit 1; }

ref="$project/reference"
amp="$project/tools/bin/micromamba"
env_prefix="$project/env"
export MAMBA_ROOT_PREFIX="$project/.mamba"
export PIP_NO_CACHE_DIR=1
export TORCH_HOME="$project/torch-cache"

if [[ ! -x "$amp" ]]; then
    mkdir -p "$project/tools"
    curl -fLsS --retry 2 https://micro.mamba.pm/api/micromamba/linux-64/latest |
        tar -xj -C "$project/tools" bin/micromamba
fi
if [[ ! -x "$env_prefix/bin/python" ]]; then
    "$amp" create -y -p "$env_prefix" --override-channels -c conda-forge python=3.11 pip mesalib=25.0.5
fi

if [[ ! -d "$ref/.git" ]]; then
    git init -q "$ref"
    git -C "$ref" remote add origin https://github.com/ripl/CamPoseOpensource
fi
revision=e0647105a0f3946581d253c55dc9fd1218fa0974
if ! git -C "$ref" cat-file -e "$revision" 2>/dev/null; then
    git -C "$ref" fetch --depth 1 origin "$revision"
fi
git -C "$ref" checkout -q --detach "$revision"
git -C "$ref" -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --depth 1 robosuite_source

python="$env_prefix/bin/python"
"$python" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
"$python" -m pip install mujoco==3.3.7 mink==0.0.13 h5py scipy einops imageio imageio-ffmpeg PyOpenGL glfw pyyaml -e "$ref/robosuite_source"

export LD_LIBRARY_PATH="$env_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$python" - <<'PY'
import ctypes
ctypes.CDLL("libOSMesa.so")
print("OSMesa library load passed.")
PY

weights="$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth"
mkdir -p "$(dirname "$weights")"
if [[ ! -s "$weights" ]]; then
    curl -fLsS --retry 2 https://download.pytorch.org/models/resnet18-f37072fd.pth -o "$weights.part"
    [[ "$(sha256sum "$weights.part")" == f37072fd* ]]
    mv "$weights.part" "$weights"
fi
echo "ALTAY SETUP READY"
