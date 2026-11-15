#!/bin/bash
# After the PISCO continued-training pipeline (Web QA included) and before PISCO top-5: pause the chain, run
# scripts/pipeline_pisco_cont_ctrl.sh, then PISCO top-5 and the queue. Log: logs/wait_cont_then_ctrl.log
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
while ! grep -q "pisco cont done" logs/pipeline_pisco_cont.log 2>/dev/null; do sleep 20; done
sleep 5
log "pausing the chain before top-5"
for pat in run_pisco_cont_then_queue.sh pipeline_pisco_top5_k10.sh "pisco_webqa5.py --data data/processed/webqa5v2_test" pipeline_lr_sweep.sh; do
  for p in $(ps -eo pid,args | awk -v s="$pat" 'index($0, s) && !/awk/ {print $1}'); do kill $p 2>/dev/null; done
  sleep 2
done
sleep 15
[ -f logs/pipeline_pisco_top5_k10.log ] && mv logs/pipeline_pisco_top5_k10.log logs/pipeline_pisco_top5_k10_aborted2.log
bash scripts/pipeline_pisco_cont_ctrl.sh >> logs/pipeline_pisco_cont_ctrl.log 2>&1
log "ctrl exited ($?)"
bash scripts/pipeline_pisco_top5_k10.sh >> logs/pipeline_pisco_top5_k10.log 2>&1
log "restarting the queue"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
