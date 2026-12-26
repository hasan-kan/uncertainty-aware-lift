#!/usr/bin/env bash
# Queues the last training job: four training chains and the comparison after them. Refuses to submit twice.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
q=$(squeue -h -u "$USER") || { echo "queue not readable"; exit 1; }
[[ -z $q ]] || { echo "Jobs already in the queue:"; echo "$q"; exit 1; }
[[ -e live/need_old.txt ]] || cp live/need.txt live/need_old.txt
for s in 19000 20000 21000; do
    echo "weights/B3_max5_shrink/B3_max5_shrink_epoch_$s.pt"
    for k in 1 2; do echo "weights/B3_max5_seed_$k/B3_max5_seed_${k}_epoch_$s.pt"; done
done > live/need.txt
s() { sbatch --parsable "$@" 2>> logs/submit.log | grep -oE '[0-9]{6,}' | tail -1; }
a=$(s -J last-1 last.slurm B2_rerun_seed_1 B3_max5_seed_1)
b=$(s -J last-2 last.slurm B2_rerun_seed_2 B3_max5_seed_2)
d=$(s -J last-3 last.slurm B3ft_altay_seed_0 B4ft_altay_seed_1 B3ft_altay_seed_2)
f=$(s -J last-4 last.slurm B4ft_altay_seed_0 B3ft_altay_seed_1 B4ft_altay_seed_2)
[[ -n $a && -n $b && -n $d && -n $f ]] || { echo "NOT ALL QUEUED: $a $b $d $f"; tail -20 logs/submit.log; exit 1; }
g=$(s -J last-compare -t 06:00:00 --dependency=afterok:$a:$b:$d:$f last.slurm compare)
echo "$a $b $d $f $g" | tee jobs.txt
