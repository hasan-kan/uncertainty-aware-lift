#!/usr/bin/env bash
# Queues the last training: two jobs with two chains each, then the comparison. Refuses to submit twice.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
q=$(squeue -h -u "$USER") || { echo "queue not readable"; exit 1; }
[[ -z $q ]] || { echo "Jobs already in the queue:"; echo "$q"; exit 1; }
s() { sbatch --parsable "$@" 2>> logs/submit.log | grep -oE '[0-9]{6,}' | tail -1; }
a=$(s -J last-ft last_h200.slurm B3ft_altay_seed_0,B4ft_altay_seed_1,B3ft_altay_seed_2 B4ft_altay_seed_0,B3ft_altay_seed_1,B4ft_altay_seed_2)
b=$(s -J last-max5 last_h200.slurm B2_rerun_seed_1,B3_max5_seed_1 B2_rerun_seed_2,B3_max5_seed_2)
[[ -n $a && -n $b ]] || { echo "NOT ALL QUEUED: $a $b"; tail -8 logs/submit.log; exit 1; }
g=$(s -J last-compare -t 06:00:00 --dependency=afterok:$a:$b last_h200.slurm compare)
echo "$a $b $g" | tee jobs.txt
