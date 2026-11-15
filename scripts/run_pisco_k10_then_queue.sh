#!/bin/bash
# 2026-11-04 (user): PISCO lr 3e-2 K=10 on Table 4 first, then resume the queue (pipeline_lr_sweep.sh: the
# best-of-random control resumes, finished seeds skipped). Log: logs/run_pisco_k10_then_queue.log
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
bash scripts/pipeline_pisco_k10.sh >> logs/pipeline_pisco_k10.log 2>&1
log "restarting the queue"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
