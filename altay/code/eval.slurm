#!/bin/bash
#SBATCH -J b3-eval
#SBATCH -A rtp001
#SBATCH -p a100x4q
#SBATCH -N 1
#SBATCH -n 64
#SBATCH --gres=gpu:4
#SBATCH -t 12:00:00
#SBATCH -o logs/eval-%j.log
# 60 rollouts at a time over four GPUs. Resubmitting continues.
set -euo pipefail
source job_env.sh
"$py" b3_eval.py 15
