#!/bin/bash
#SBATCH -J b4-s0-h200
#SBATCH -A ul0001
#SBATCH -p h200q
#SBATCH -N 1
#SBATCH -n 192
#SBATCH -t 1-00:00:00
#SBATCH -o b4-h200-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(pwd -P)"
source_project="$(cd "${1:?Supply the running seed-0 A100 directory}" && pwd -P)"
if [[ "$project" == "$source_project" ]]; then
    echo "Submit the H200 job from its own run directory." >&2
    exit 1
fi

exec 9>"$project/.h200-run.lock"
flock -n 9
export TORCH_HOME="$project/torch-cache"
export OMP_NUM_THREADS=4
export LD_LIBRARY_PATH="$project/env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

nvidia-smi -L
"$project/env/bin/python" -u - "$source_project" <<'PY'
import json
from pathlib import Path
import shutil
import sys

import torch
import campose_b4 as b4

if not torch.cuda.is_available() or "H200" not in torch.cuda.get_device_name(0):
    raise SystemExit("No H200 is visible as the first CUDA device on this node.")
print(f"H200 ready: {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}")

source = Path(sys.argv[1])
config = json.loads((b4.HERE / "b4_config.json").read_text())
if config != json.loads((source / "b4_config.json").read_text()):
    raise SystemExit("The H200 and A100 run configurations differ.")

if b4.checkpoint_paths():
    print("Found an H200 run checkpoint. The trainer will resume from it.")
else:
    latest = b4.HERE / b4.LATEST_CHECKPOINT
    temporary = latest.with_suffix(".import.part")
    for name in (b4.LATEST_CHECKPOINT, b4.PREVIOUS_CHECKPOINT):
        try:
            checkpoint = (source / name).open("rb")
        except FileNotFoundError:
            continue
        # Keep the opened file valid while the other job rotates checkpoint paths.
        with checkpoint, temporary.open("wb") as output:
            shutil.copyfileobj(checkpoint, output, length=8 * 1024 * 1024)
        break
    else:
        raise SystemExit(f"No saved A100 checkpoint found in {source}.")

    saved = b4.read_checkpoint(temporary, config)
    epoch = saved["epoch"]
    updates = saved["updates"]
    if not 0 < epoch <= config["train_epochs"] or updates != 3 * epoch or "optimizer" not in saved:
        raise SystemExit(f"Unexpected A100 checkpoint at epoch {epoch}, update {updates}.")
    del saved
    for milestone in config["snapshot_epochs"]:
        if milestone <= epoch:
            name = f"epoch_{milestone}.pt"
            b4.copy_checkpoint(source / name, b4.HERE / name)
    temporary.replace(latest)
    print(f"Copied A100 checkpoint at epoch {epoch}, update {updates} into the H200 run directory.")
PY

"$project/env/bin/python" -u campose_b4.py train
