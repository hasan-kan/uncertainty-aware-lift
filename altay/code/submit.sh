#!/usr/bin/env bash
# Training, B1/B2 evaluation now, B3 evaluation after both. Refuses to submit twice.
cd "$(dirname "${BASH_SOURCE[0]}")"
if ! q=$(squeue -h -u "$USER") || [[ -n "$q" ]]; then echo "Jobs already in the queue:"; echo "$q"; exit 0; fi
id() { grep -oE '[0-9]{6,}' | tail -1; }
train=$(sbatch --parsable train.slurm 2>/dev/null | id)
refs=$(sbatch --parsable -J b12-eval eval.slurm 2>/dev/null | id)
last=$(sbatch --parsable --dependency=afterok:$train,afterany:$refs eval.slurm 2>/dev/null | id)
echo "$train $refs $last" | tee jobs.txt
