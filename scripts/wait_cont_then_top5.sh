#!/bin/bash
# After the PISCO continued-training pipeline: pause the queue again, run pipeline_pisco_top5_k10.sh, restart the
# queue. Log: logs/wait_cont_then_top5.log
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
while ! grep -q "pisco cont pipeline exited" logs/wait_bestof_then_pisco_cont.log 2>/dev/null; do sleep 60; done
sleep 15
log "pausing the queue"
for p in $(ps -eo pid,args | awk '/pipeline_lr_sweep.sh|scripts\/qa_eval.py|scripts\/refine_dump.py/ && !/awk/ {print $1}'); do kill $p 2>/dev/null; done
sleep 10
bash scripts/pipeline_pisco_top5_k10.sh >> logs/pipeline_pisco_top5_k10.log 2>&1
log "restarting the queue"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
