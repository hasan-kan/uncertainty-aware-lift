#!/usr/bin/env bash
# On the login machine: keeps the two copy helpers running (they send results and models to W&B).
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
mkdir -p live
for what in metrics models; do
    pgrep -u "$USER" -f "[w]andb_live.py $what" > /dev/null && continue
    [[ $what == metrics && $(grep -ls '"finished"' $(env/bin/python -c 'import last_common as l; print(*(f"live/{x}.jsonl" for x in l.LOGS))') 2>/dev/null | wc -l) == 11 ]] && continue
    nohup setsid nice -n 10 env/bin/python -u wandb_live.py $what >> live/$what.log 2>&1 < /dev/null &
    echo "started $what"
done
