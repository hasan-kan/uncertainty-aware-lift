#!/bin/bash
#SBATCH -J b4-contest
#SBATCH -A rtp001
#SBATCH -p a100x4q
#SBATCH -N 1
#SBATCH -n 64
#SBATCH --gres=gpu:4
#SBATCH -t 02:00:00
#SBATCH -o logs/b4-contest-%j.log
# Hasan's B4, our B4 and the blend of B2 and B3 on the same 400 new scenes. No training. Resubmitting skips finished rollouts.
set -euo pipefail
source job_env.sh
"$py" contest.py run 15
