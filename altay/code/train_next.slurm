#!/bin/bash
#SBATCH -J b3-b4
#SBATCH -A rtp001
#SBATCH -p a100x4q
#SBATCH -N 1
#SBATCH -n 64
#SBATCH --gres=gpu:4
#SBATCH -t 06:00:00
#SBATCH -o logs/b3-b4-%j.log
# One GPU each: B3 with a limit of 3, B3 with a limit of 5, B4 with sigma inside the network, and the new pose finder, its B2 test and the B2/B3 blends.
# Resubmitting continues the policies from their last save and skips finished rollouts.
set -euo pipefail
source job_env.sh
export LOCAL_DIR=/dev/shm/b4train-$SLURM_JOB_ID
mkdir -p "$LOCAL_DIR"; trap 'rm -rf "$LOCAL_DIR"' EXIT
on_gpu() {   # on_gpu GPU LOG COMMAND...
    local gpu=$1 log=$2 try; shift 2
    export CUDA_VISIBLE_DEVICES=$gpu
    [[ $MUJOCO_GL == egl ]] && export MUJOCO_EGL_DEVICE_ID=$gpu
    for try in 1 2 3; do
        if "$py" "$@" >> "logs/$log.log" 2>&1; then return 0; fi
        echo "$log failed (try $try), see logs/$log.log"; sleep 20
    done
    return 1
}
on_gpu 0 B3_max3_shrink tune_train.py B3_max3_shrink 15 & a=$!
on_gpu 1 B3_max5_shrink tune_train.py B3_max5_shrink 15 & b=$!
on_gpu 2 B4_max5_sigma tune_train.py B4_max5_sigma 15 & d=$!
{ ok=0
  { on_gpu 3 POSE_finder pose_finder.py 15 && on_gpu 3 B2_corrected combo_eval.py run corrected 3 15; } || ok=1
  on_gpu 3 B4_mixes combo_eval.py run mixes 3 15 || ok=1
  exit $ok; } & f=$!
bad=0; for p in $a $b $d $f; do wait $p || bad=1; done
[[ $bad == 0 ]] && echo "ALL FINISHED"
exit $bad
