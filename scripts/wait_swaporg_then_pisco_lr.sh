#!/bin/bash
# Reordered 2026-11-03 (user): PISCO refinement lr sweep before the best-of-random control. Waits for the running
# Swap-Org step (pipeline_swaporg_published.sh, PID given as $1) to exit, runs scripts/pipeline_pisco_lr.sh, then
# restarts scripts/pipeline_lr_sweep.sh (finished steps are skipped; next comes pipeline_random_bestof.sh).
# Log: logs/wait_swaporg_then_pisco_lr.log
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 $1 2>/dev/null; do sleep 60; done
sleep 20
log "PISCO lr sweep"
bash scripts/pipeline_pisco_lr.sh >> logs/pipeline_pisco_lr.log 2>&1
log "restarting the queue"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
