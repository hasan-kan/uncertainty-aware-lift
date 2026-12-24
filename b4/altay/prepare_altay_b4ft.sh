#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
project="$(pwd -P)"
source_project="$(cd "${1:-$HOME/b4-altay}" && pwd -P)"

if [[ "$project" == "$source_project" ]]; then
    echo "Run this script from a separate B4ft directory." >&2
    exit 1
fi

for path in env/bin/python reference/policy_robosuite/train.py \
    torch-cache/hub/checkpoints/resnet18-f37072fd.pth liftrand_eef_delta.hdf5 \
    lift_osmesa_readback.py colab_b4_rgb_recovery.py; do
    if [[ ! -s "$source_project/$path" ]]; then
        echo "Missing Altay setup file: $source_project/$path" >&2
        exit 1
    fi
done

for path in campose_b4.py b4_finetune.py b4ft_metrics.py b4ft_config.json B2_seed_0_epoch_20000.pt; do
    if [[ ! -s "$path" || -L "$path" ]]; then
        echo "Copy $path into $project first." >&2
        exit 1
    fi
done

if [[ -L b4_config.json ]] || { [[ -e b4_config.json ]] && ! cmp -s b4_config.json b4ft_config.json; }; then
    echo "Existing b4_config.json differs from the B4ft configuration." >&2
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
    cp b4ft_config.json b4_config.json
fi
echo "ALTAY B4FT SETUP READY: $project"
