#!/bin/bash
#SBATCH -J seeds-train
#SBATCH -A rtp001
#SBATCH -p a100x4q
#SBATCH -N 1
#SBATCH -n 64
#SBATCH --gres=gpu:4
#SBATCH -t 12:00:00
#SBATCH -o logs/seeds-train-%j.log
# Four GPUs side by side; 15 image-drawing processes per GPU. Resubmitting continues from the last save.
set -euo pipefail
source job_env.sh
on_gpu() {   # on_gpu GPU RUN...
    local gpu=$1 run try ok; shift
    export CUDA_VISIBLE_DEVICES=$gpu
    [[ $MUJOCO_GL == egl ]] && export MUJOCO_EGL_DEVICE_ID=$gpu
    for run in "$@"; do
        ok=0
        for try in 1 2 3; do
            if "$py" seeds_train.py "$run" 15 >> "logs/$run.log" 2>&1; then ok=1; break; fi
            echo "$run failed (try $try), see logs/$run.log"; sleep 20
        done
        [[ $ok == 1 ]] || return 1
    done
}
on_gpu 0 B1_seed_1 & a=$!
on_gpu 1 B1_seed_2 & b=$!
on_gpu 2 B2_seed_1 & c=$!
on_gpu 3 B2_seed_2 & d=$!
bad=0; for p in $a $b $c $d; do wait $p || bad=1; done
[[ $bad == 0 ]] && echo "ALL TRAINING FINISHED"
exit $bad
