#!/bin/bash
# The work of report.slurm: two more seeds of the pose finder, the final test, pictures and tables.
set -euo pipefail
"$py" report_test.py prepare

finder() {      # one more seed of the pose finder, then its calibration
    local s=$1 try
    if [[ -e input/report/POSE_finder_seed_$s.pt ]]; then "$py" report_test.py calibrate "$s"; return; fi
    for try in 1 2 3; do
        if FINDER_SEED=$s "$py" pose_finder.py 28 >> "logs/POSE_finder_seed_$s.log" 2>&1; then
            cp "weights/POSE_finder_seed_$s/POSE_finder_seed_${s}_epoch_36000.pt" "input/report/POSE_finder_seed_$s.pt"
            "$py" report_test.py calibrate "$s"
            return 0
        fi
        echo "pose finder seed $s failed (try $try), see logs/POSE_finder_seed_$s.log"; sleep 20
    done
    return 1
}
"$py" report_test.py run policies 36 & policies=$!
"$py" report_test.py calibrate 0 & zero=$!
finder 1 & one=$!
finder 2 & two=$!
bad=0
if wait $zero && wait $one && wait $two; then
    "$py" report_test.py run finder 24 || bad=1
else
    echo "POSE FINDER TRAINING FAILED"; bad=1
fi
wait $policies || bad=1
"$py" report_test.py media || echo "media failed"
"$py" report_test.py summary || bad=1
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
[[ $bad == 0 ]] && echo "ALL FINISHED" || echo "NOT COMPLETE"
exit $bad
