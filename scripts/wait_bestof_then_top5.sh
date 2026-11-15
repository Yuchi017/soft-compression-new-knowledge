#!/bin/bash
# PISCO top-5 K=10 failed with batch 8 (out of memory) on 2026-11-04; rerun with batch 4 once the best-of-random
# control is done, pausing the queue (Qwen lr sweep) meanwhile. Log: logs/wait_bestof_then_top5.log
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
while ! grep -q "random best-of done" logs/pipeline_random_bestof.log 2>/dev/null; do sleep 60; done
sleep 10
log "pausing the queue"
for p in $(ps -eo pid,args | awk '/pipeline_lr_sweep.sh|scripts\/qa_eval.py|scripts\/refine_dump.py/ && !/awk/ {print $1}'); do kill $p 2>/dev/null; done
sleep 15
bash scripts/pipeline_pisco_top5_k10.sh >> logs/pipeline_pisco_top5_k10.log 2>&1
log "top-5 exited ($?)"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
