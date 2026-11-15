#!/bin/bash
# 2026-11-04 (user): PISCO continued training and its evals now, then PISCO top-5 with lr 3e-2 K=10, then resume the
# queue (pipeline_lr_sweep.sh: best-of-random control resumes, finished seeds skipped; then Qwen lr sweep).
# Log: logs/run_pisco_cont_then_queue.log
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
log "pisco cont"
bash scripts/pipeline_pisco_cont.sh >> logs/pipeline_pisco_cont.log 2>&1
rc=$?; log "pisco cont pipeline exited ($rc)"
[ $rc -eq 0 ] || { log "stopping: fix the PISCO pipeline first"; exit 1; }
bash scripts/pipeline_pisco_top5_k10.sh >> logs/pipeline_pisco_top5_k10.log 2>&1
log "restarting the queue"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
