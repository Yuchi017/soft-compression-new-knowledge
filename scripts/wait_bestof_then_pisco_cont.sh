#!/bin/bash
# After the best-of-random control: pause the queue, run scripts/pipeline_pisco_cont.sh, then restart
# scripts/pipeline_lr_sweep.sh (finished steps skipped; next: Qwen lr sweep). Log: logs/wait_bestof_then_pisco_cont.log
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
while ! grep -q "random best-of done" logs/pipeline_random_bestof.log 2>/dev/null; do sleep 60; done
sleep 10
log "pausing the queue"
for p in $(ps -eo pid,args | awk '/pipeline_lr_sweep.sh|scripts\/qa_eval.py|scripts\/refine_dump.py/ && !/awk/ {print $1}'); do kill $p 2>/dev/null; done
sleep 10
bash scripts/pipeline_pisco_cont.sh >> logs/pipeline_pisco_cont.log 2>&1
log "pisco cont pipeline exited ($?)"
log "restarting the queue"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
