#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
project="$(pwd -P)"
source_project="$(cd "${1:-$HOME/b4-altay}" && pwd -P)"

if [[ "$project" == "$source_project" ]]; then
    echo "Run this script from the separate seed-1 directory." >&2
    exit 1
fi

for path in env/bin/python reference/policy_robosuite/train.py \
    torch-cache/hub/checkpoints/resnet18-f37072fd.pth liftrand_eef_delta.hdf5 \
    lift_osmesa_readback.py colab_b4_rgb_recovery.py; do
    if [[ ! -s "$source_project/$path" ]]; then
        echo "Missing seed-0 setup file: $source_project/$path" >&2
        exit 1
    fi
done

if [[ ! -f campose_b4.py || -L campose_b4.py || ! -s b4_seed1_config.json ]]; then
    echo "Copy the seed-1 runner and configuration into $project first." >&2
    exit 1
fi

if [[ -L b4_config.json ]] || { [[ -e b4_config.json ]] && ! cmp -s b4_config.json b4_seed1_config.json; }; then
    echo "Existing b4_config.json differs from the seed-1 configuration." >&2
    exit 1
fi

for item in env reference torch-cache liftrand_eef_delta.hdf5 lift_osmesa_readback.py colab_b4_rgb_recovery.py; do
    target="$source_project/$item"
    if [[ -L "$item" && "$(readlink "$item")" == "$target" ]]; then
        continue
    fi
    ln -sT "$target" "$item"
done

if [[ ! -e b4_config.json ]]; then
    cp b4_seed1_config.json b4_config.json
fi
echo "ALTAY SEED 1 SETUP READY: $project"
