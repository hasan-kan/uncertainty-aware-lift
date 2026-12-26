#!/usr/bin/env bash
# Login machine: puts the 36 models of the final test into input/report. Copies only; every file is compared with its checksum.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
set -euo pipefail
mkdir -p input/report
# 1. free space: max5 models and resume files, only if W&B and the PC both have a checked copy
for f in weights/B3_max5_shrink/*.pt weights/B3_max5_seed_?/*.pt resume/B3_max5_seed_?.pt; do
    [[ -e $f ]] || continue
    line="$(nice md5sum "$f" | cut -d' ' -f1) $f"
    if grep -qxF "$line" live/uploaded.txt && grep -qxF "$line" live/on_pc.txt; then rm "$f"; echo "freed $f"; else echo "KEPT $f"; fi
done
[[ -s live/need.txt ]] && mv live/need.txt live/need_before_report.txt
: > live/need.txt
# 2. models that are already here (links, or moved from weights/)
ln -sfn "$PWD/input/contest/POSE_finder_epoch_36000.pt" input/report/POSE_finder_seed_0.pt
for f in input/B[12]_seed_0_epoch_{18,19,20}000.pt input/B2_seed_[12]_epoch_20000.pt; do ln -sfn "$PWD/$f" "input/report/$(basename "$f")"; done
for f in weights/B3ft_altay_seed_?/*_epoch_{1,2,3}000.pt; do if [[ -e $f ]]; then mv "$f" input/report/; fi; done
# 3. the others come back from W&B
for run in B1_seed_1 B1_seed_2 B2_seed_1 B2_seed_2 B4ft_altay_seed_0 B4ft_altay_seed_1 B4ft_altay_seed_2 B3ft_altay_seed_0 B3ft_altay_seed_1 B3ft_altay_seed_2; do
    case $run in B[12]_*) epochs="18000 19000 20000";; *) epochs="1000 2000 3000";; esac
    for e in $epochs; do
        name=${run}_epoch_$e.pt
        [[ -e input/report/$name ]] && continue
        nice env/bin/python wandb_live.py get "weights/$run/$name" > /dev/null
        mv "live/restore/$name" "input/report/$name"; echo "$(date +%H:%M) brought back $name"
    done
done
echo "models in input/report: $(ls input/report/B*.pt | wc -l) of 36"; du -sh .
echo STAGED
