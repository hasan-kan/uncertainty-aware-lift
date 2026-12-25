#!/usr/bin/env bash
# Uploads every offline W&B run. The first time, it asks for the W&B key (typed or pasted by you, not shown on screen).
cd "$(dirname "${BASH_SOURCE[0]}")"
test -f ~/.netrc || env/bin/wandb login || exit 1
for run in wandb/offline-run-*; do env/bin/wandb sync --include-synced "$run"; done
