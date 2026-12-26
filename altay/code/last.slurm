#!/bin/bash
#SBATCH -A rtp001
#SBATCH -p gpu2dq
#SBATCH -N 1
#SBATCH -n 64
#SBATCH --gres=gpu:1
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.log
# sbatch -J last-1 last.slurm RUN RUN...     trains these runs one after the other on one GPU (recipes: last_common.py)
# sbatch -J last-compare last.slurm compare  B3ft against our B3
# Resubmitting continues from the last save and skips finished rollouts.
set -euo pipefail
source job_env.sh
export CUDA_VISIBLE_DEVICES=0
[[ $MUJOCO_GL == egl ]] && export MUJOCO_EGL_DEVICE_ID=0
"$py" -c 'import os, b3_common as c; env = c.build_env(); x = env.sim.render(camera_name="agentview", height=256, width=256, depth=False); print("pictures work:", c.usable(x), flush=True); os._exit(0 if c.usable(x) else 1)'
memory=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if (( memory > 70000 )); then load=40; export TEST_WORKERS=30; else load=24; export TEST_WORKERS=14; fi
if [[ $1 == compare ]]; then
    "$py" last_eval.py compare $TEST_WORKERS
    echo "ALL FINISHED"; exit 0
fi
bad=0
for run in "$@"; do
    ok=0
    for try in 1 2 3; do
        if "$py" last_train.py "$run" $load >> "logs/$run.log" 2>&1; then ok=1; break; fi
        echo "$run failed (try $try), see logs/$run.log"; sleep 20
    done
    [[ $ok == 1 ]] && echo "$run finished" || bad=1
done
exit $bad
