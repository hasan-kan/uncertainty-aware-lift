#!/usr/bin/env bash
# Installs Python, torch, robosuite and the pinned reference code. Run on the login machine (it has internet). Adapted from Hasan's prepare_altay.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"; project="$PWD"
ref="$project/reference"; mamba="$project/tools/bin/micromamba"; env_prefix="$project/env"
export MAMBA_ROOT_PREFIX="$project/.mamba" PIP_NO_CACHE_DIR=1 TORCH_HOME="$project/torch-cache"
if [[ ! -x "$mamba" ]]; then
    mkdir -p "$project/tools"
    curl -fLsS --retry 2 https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$project/tools" bin/micromamba
fi
[[ -x "$env_prefix/bin/python" ]] || "$mamba" create -y -p "$env_prefix" --override-channels -c conda-forge python=3.11 pip mesalib=25.0.5
rev=e0647105a0f3946581d253c55dc9fd1218fa0974
[[ -d "$ref/.git" ]] || { git init -q "$ref"; git -C "$ref" remote add origin https://github.com/ripl/CamPoseOpensource; }
git -C "$ref" cat-file -e "$rev" 2>/dev/null || git -C "$ref" fetch -q --depth 1 origin "$rev"
git -C "$ref" checkout -q --detach "$rev"
git -C "$ref" -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --depth 1 robosuite_source
py="$env_prefix/bin/python"
"$py" -m pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
"$py" -m pip install -q mujoco==3.3.7 mink==0.0.13 h5py scipy einops imageio imageio-ffmpeg PyOpenGL glfw pyyaml matplotlib wandb -e "$ref/robosuite_source"
w="$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth"; mkdir -p "$(dirname "$w")"
[[ -s "$w" ]] || { curl -fLsS --retry 2 https://download.pytorch.org/models/resnet18-f37072fd.pth -o "$w.part"; [[ "$(sha256sum "$w.part")" == f37072fd* ]]; mv "$w.part" "$w"; }
rm -rf "$project/.mamba/pkgs"
echo "SETUP READY"; du -sh "$project"
