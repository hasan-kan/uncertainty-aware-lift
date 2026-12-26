#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
project="$(pwd -P)"
source_project="$(cd "${1:-$HOME/b4-altay-seed1}" && pwd -P)"

if [[ "$project" == "$source_project" || ! -s campose_b4.py || -L campose_b4.py ]]; then
    echo "Copy campose_b4.py into a separate, empty seed-0 run directory first." >&2
    exit 1
fi

for path in ./*.pt ./*.part; do
    if [[ -e "$path" || -L "$path" ]]; then
        echo "Found $path. Use a new run directory for a fresh start." >&2
        exit 1
    fi
done

for path in b4_config.json b4_check.slurm b4_train.slurm env/bin/python \
    reference/policy_robosuite/train.py torch-cache/hub/checkpoints/resnet18-f37072fd.pth \
    liftrand_eef_delta.hdf5 lift_osmesa_readback.py colab_b4_rgb_recovery.py; do
    if [[ ! -s "$source_project/$path" ]]; then
        echo "Missing seed-1 setup file: $source_project/$path" >&2
        exit 1
    fi
done

"$source_project/env/bin/python" - "$source_project/b4_config.json" <<'PY'
import json
from pathlib import Path
import sys

config = json.loads(Path(sys.argv[1]).read_text())
if (
    config.get("seed") != 1
    or config.get("start_from_scratch") is not True
    or config.get("smoke_test") is not False
    or config.get("train_epochs") != 20_000
    or config.get("renderer") != "osmesa"
    or "init_b2_sha256" in config
):
    raise SystemExit("Expected the normal 20,000-epoch seed-1 Altay configuration.")

config.update(seed=0, snapshot_epochs=[18_000, 19_000, 20_000])
destination = Path("b4_config.json")
if destination.is_symlink():
    raise SystemExit("Existing b4_config.json is a symlink. Use a separate run directory.")
if destination.exists():
    if json.loads(destination.read_text()) != config:
        raise SystemExit("Existing b4_config.json differs from the fresh seed-0 configuration.")
else:
    with destination.open("x") as file:
        json.dump(config, file, indent=2)
        file.write("\n")
PY

for item in env reference torch-cache liftrand_eef_delta.hdf5 lift_osmesa_readback.py colab_b4_rgb_recovery.py; do
    target="$source_project/$item"
    if [[ -L "$item" && "$(readlink "$item")" == "$target" ]]; then
        continue
    fi
    if [[ -e "$item" || -L "$item" ]]; then
        echo "Existing setup path differs: $project/$item" >&2
        exit 1
    fi
    ln -s "$target" "$item"
done

for item in b4_check.slurm b4_train.slurm; do
    if [[ -L "$item" ]] || { [[ -e "$item" ]] && ! cmp -s "$item" "$source_project/$item"; }; then
        echo "Existing Slurm script differs: $project/$item" >&2
        exit 1
    fi
    if [[ ! -e "$item" ]]; then
        cp "$source_project/$item" "$item"
    fi
    bash -n "$item"
done

echo "ALTAY FRESH SEED 0 SETUP READY: $project"
