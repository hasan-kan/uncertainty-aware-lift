#!/bin/bash
#SBATCH -J b4-train
#SBATCH -A ul0001
#SBATCH -p a100q
#SBATCH -N 1
#SBATCH -n 64
#SBATCH --gres=gpu:1
#SBATCH -t 1-06:00:00
#SBATCH -o b4-train-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$PWD"
export TORCH_HOME="$project/torch-cache"
export OMP_NUM_THREADS=4
export LD_LIBRARY_PATH="$project/env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

nvidia-smi -L
"$project/env/bin/python" -u campose_b4.py train
