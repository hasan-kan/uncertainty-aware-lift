#!/bin/bash
#SBATCH -J report-test
#SBATCH -A rtp001
#SBATCH -p h200q
#SBATCH -N 1
#SBATCH -n 192
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.log
# The last job: two more seeds of the pose finder and the final test of all models (report_test.py), on one H200 (143 GB).
# GPU memory: 36 test processes (about 70 GB) beside the two trainings (about 25 GB), later 36 + 24 test processes (about 115 GB).
# The work is in report_steps.sh. If it fails, the job keeps the machine for 30 minutes, so that a mistake can be corrected:
# replace the wrong file, then "touch logs/retry". Finished attempts and pose finders are skipped, also when the job is submitted again.
set -euo pipefail
source job_env.sh
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
export LOCAL_DIR=/dev/shm/report-$SLURM_JOB_ID
mkdir -p "$LOCAL_DIR"; trap 'rm -rf "$LOCAL_DIR"' EXIT
"$py" -c 'import os, torch, b3_common as c; torch.ones(1).cuda(); env = c.build_env(); x = env.sim.render(camera_name="agentview", height=256, width=256, depth=False); print("pictures work:", c.usable(x), flush=True); os._exit(0 if c.usable(x) else 1)'
export py
for round in 1 2 3; do
    rm -f logs/retry
    if bash report_steps.sh; then exit 0; fi
    echo "$(date +%H:%M) ROUND $round FAILED, waiting 30 minutes for logs/retry"
    for i in $(seq 180); do [[ -e logs/retry ]] && break; sleep 10; done
    [[ -e logs/retry ]] || exit 1
done
exit 1
