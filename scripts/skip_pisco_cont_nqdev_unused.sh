#!/bin/bash
# 2026-11-04 (user): no NQ dev eval for the PISCO continued-training runs either. Stops any pisco_webqa5.py run on
# pisco_gold_nqdev1000 (checkpoints and the base) until the pipeline logs "pisco cont done".
# Log: logs/skip_pisco_cont_nqdev.log
cd "$(dirname "$0")/.."
while ! grep -q "pisco cont done" logs/pipeline_pisco_cont.log 2>/dev/null; do
  for p in $(ps -eo pid,args | awk '/pisco_webqa5.py/ && /pisco_gold_nqdev1000/ && !/awk/ {print $1}'); do
    kill $p && echo "[$(date '+%F %T')] stopped NQ dev eval $p"
  done
  sleep 10
done
