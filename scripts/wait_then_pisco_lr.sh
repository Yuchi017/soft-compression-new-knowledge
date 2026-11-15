#!/bin/bash
# Runs scripts/pipeline_pisco_lr.sh once tonight's queue has finished the best-of-random control, pausing the queue
# meanwhile (it resumes afterwards; finished steps are skipped). Log: logs/wait_then_pisco_lr.log
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
while ! grep -q "random best-of done" logs/pipeline_random_bestof.log 2>/dev/null; do sleep 120; done
sleep 20
log "pausing the queue"
for p in $(ps -eo pid,args | awk '/pipeline_lr_sweep.sh|pipeline_scale_extra.sh|pipeline_wiki_more.sh|scripts\/train.py|scripts\/qa_eval.py|scripts\/refine_dump.py/ && !/awk/ {print $1}'); do kill $p 2>/dev/null; done
sleep 10
bash scripts/pipeline_pisco_lr.sh >> logs/pipeline_pisco_lr.log 2>&1
log "restarting the queue"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
