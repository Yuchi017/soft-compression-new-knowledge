#!/bin/bash
# Rerun of scripts/wiki_more_newdata_check.sh (its refinement ran out of memory next to another refinement).
# Runs when GPU 1 is free of other refinement/training: after scripts/pipeline_webqa_scale.sh has finished and
# restarted the queue, it pauses the queue again, runs the check, and restarts it (the queue skips finished runs).
# Log: logs/wiki_more_newdata_check2.log
cd "$(dirname "$0")/.."
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
log() { echo "[$(date '+%F %T')] $*"; }
while ! grep -q "web qa scale done" logs/pipeline_webqa_scale.log 2>/dev/null; do sleep 60; done
sleep 15
log "pausing the queue"
for p in $(ps -eo pid,args | awk '/pipeline_lr_sweep.sh|pipeline_scale_extra.sh|scripts\/train.py|scripts\/qa_eval.py|scripts\/refine_dump.py/ && !/awk/ {print $1}'); do kill $p 2>/dev/null; done
sleep 10
for r in newdata_swap_new20580_B newdata_swap_mix20580_B; do
  d=$M/$r; [ -d $d ] && [ ! -d $d/final ] && { mv $d ${d}_aborted3; [ -f logs/$r.log ] && mv logs/$r.log logs/${r}_aborted3.log; log "moved partial $d"; }
done
bash scripts/wiki_more_newdata_check.sh
log "restarting the queue"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
