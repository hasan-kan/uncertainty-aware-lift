#!/bin/bash
#SBATCH -A rtp001
#SBATCH -p h200q
#SBATCH -N 1
#SBATCH -n 192
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.log
# One H200 (143 GB) and 96 cores per machine: two chains share it. Submitted by submit_last_h200.sh.
#   last_h200.slurm RUN,RUN RUN,RUN     each argument is one chain (commas, because sbatch here splits at spaces); chains run at the same time
#   last_h200.slurm compare                        B3ft against our B3
# Resubmitting continues from the last save and skips finished rollouts.
set -euo pipefail
source job_env.sh
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
"$py" -c 'import os, torch, b3_common as c; torch.ones(1).cuda(); env = c.build_env(); x = env.sim.render(camera_name="agentview", height=256, width=256, depth=False); print("pictures work:", c.usable(x), flush=True); os._exit(0 if c.usable(x) else 1)'
if [[ $1 == compare ]]; then
    "$py" last_eval.py compare 48
    echo "ALL FINISHED"; exit 0
fi
export TEST_WORKERS=30
chain() {
    local run try ok all=0
    for run in ${1//,/ }; do
        ok=0
        for try in 1 2 3; do
            if "$py" last_train.py "$run" 36 >> "logs/$run.log" 2>&1; then ok=1; break; fi
            echo "$run failed (try $try), see logs/$run.log"; sleep 20
        done
        [[ $ok == 1 ]] && echo "$run finished" || all=1
    done
    return $all
}
jobs_=(); for runs in "$@"; do chain "$runs" & jobs_+=($!); done
bad=0; for p in "${jobs_[@]}"; do wait $p || bad=1; done
exit $bad
