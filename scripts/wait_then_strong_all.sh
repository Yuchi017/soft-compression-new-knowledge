#!/bin/bash
# Waits for tonight's queue to finish the best-of-random control (scripts/pipeline_random_bestof.sh, run by
# scripts/pipeline_lr_sweep.sh), pauses the queue, runs scripts/pipeline_strong_all.sh, then restarts the queue
# (finished steps are skipped; the lr sweep resumes). Log: logs/wait_then_strong_all.log
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
while ! grep -q "random best-of done" logs/pipeline_random_bestof.log 2>/dev/null; do sleep 120; done
sleep 20
log "pausing the queue"
for p in $(ps -eo pid,args | awk '/pipeline_lr_sweep.sh|pipeline_scale_extra.sh|pipeline_wiki_more.sh|scripts\/train.py|scripts\/qa_eval.py|scripts\/refine_dump.py|scripts\/refine_controls.py/ && !/awk/ {print $1}'); do kill $p 2>/dev/null; done
sleep 10
bash scripts/pipeline_strong_all.sh >> logs/pipeline_strong_all.log 2>&1
log "restarting the queue"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
