#!/usr/bin/env bash
# Runs on the PC (Git Bash):  bash watch_and_download.sh JOB_ID...
# Every 5 minutes: keeps the W&B helpers on Altay running, copies results and EVERY checkpoint to results/ and compares checksums.
# Stops when the given jobs are over and all is copied, or when a job in ~/b3/jobs.txt failed. A dropped VPN only delays it.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
H=${ALTAY_LOGIN:?set it to USER@altay.uhem.itu.edu.tr}
opts=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
wait_for=$(IFS='|'; echo "$*")
mkdir -p results; touch results/verified.txt
quiet=0
remote() { ssh "${opts[@]}" $H "cd ~/b3 && $1" < /dev/null; }
results() {
    remote 'tar --exclude=live/restore -czf - logs jobs.txt $(ls -d eval_dev eval_seeds eval_curve eval_tune eval_final eval_b4 eval_contest eval_last_peak eval_last_b3 eval_report live wandb 2>/dev/null) 2>/dev/null; [ $? -le 1 ]' > results/latest.part \
        && tar -xzf results/latest.part -C results 2>/dev/null
    rm -f results/latest.part
}
models() {      # lines "md5 path": uploaded files, and finished files that could not be uploaded
    local list left=0 sum name
    list=$(remote 'cat live/uploaded.txt 2>/dev/null; for f in $(find weights resume -name "*.pt" -mmin +45); do grep -qs " $f$" live/uploaded.txt || md5sum $f | sed "s/  / /"; done') || return 1
    while read -r sum name; do
        [[ -z $name ]] && continue
        grep -qxF "$sum $name" results/verified.txt && continue
        mkdir -p "results/$(dirname "$name")"
        if [[ "$(md5sum "results/$name" 2>/dev/null | cut -d' ' -f1 | tr -d '\\')" != "$sum" ]]; then
            if remote "test -e $name"; then
                scp -q "${opts[@]}" "$H:b3/$name" "results/$name.part" < /dev/null
            elif remote "env/bin/python wandb_live.py get $name"; then
                scp -q "${opts[@]}" "$H:b3/live/restore/$(basename "$name")" "results/$name.part" < /dev/null
                remote "rm -f live/restore/$(basename "$name")"
            fi
            if [[ "$(md5sum "results/$name.part" 2>/dev/null | cut -d' ' -f1 | tr -d '\\')" != "$sum" ]]; then left=1; continue; fi
            mv "results/$name.part" "results/$name"
        fi
        echo "$sum $name" >> results/verified.txt; echo "$(date +%H:%M) copied and checked $name"
    done <<< "$list"
    scp -q "${opts[@]}" results/verified.txt $H:b3/live/on_pc.txt < /dev/null
    return $left
}
while true; do
    state=$(remote 'sacct -X -n -P -j $(tr " " "," < jobs.txt) -o jobid,jobname,state')
    if [[ -n $state ]]; then
        remote 'bash live.sh'
        if [[ $state != "$shown" ]]; then
            echo "$(date +%H:%M) $(cut -d'|' -f2,3 <<< "$state" | tr '\n' ' ')"; shown=$state
        fi
        over=1; grep -E "^($wait_for)\|" <<< "$state" | grep -qvE '\|COMPLETED$' && over=0
        results
        if [[ $state == *'seeds-train|COMPLETED'* && $synced != "$over" ]]; then
            remote 'for r in wandb/offline-run-*seed*; do env/bin/wandb sync --include-synced $r > /dev/null 2>&1; done'; synced=$over
        fi
        models; all=$?
        if grep -qE 'FAILED|TIMEOUT|CANCELLED|NODE_FAIL|OUT_OF_ME' <<< "$state"; then echo "A JOB DID NOT FINISH"; exit 1; fi
        [[ $over == 1 && $all == 0 ]] && quiet=$((quiet + 1)) || quiet=0
        if [[ $quiet -ge 2 ]]; then         # twice, because a model can be uploaded just after the list was read
            waiting=$(remote 'pgrep -u $USER -f "[w]andb_live.py models" > /dev/null && [ -e live/LAST_B3_comparison.jsonl ] && echo yes')
            [[ $waiting != yes ]] && { echo "JOBS $* ARE OVER"; exit 0; }
        fi
    fi
    sleep 300
done
