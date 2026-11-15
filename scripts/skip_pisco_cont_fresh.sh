#!/bin/bash
# 2026-11-04 (user): no Fresh eval for the PISCO continued-training runs. pipeline_pisco_cont.sh is running and cannot
# be edited, so this stops any Fresh eval it starts (pisco_webqa5.py on pisco_gold_fresh with --lora) until the
# pipeline logs "pisco cont done". Log: logs/skip_pisco_cont_fresh.log
cd "$(dirname "$0")/.."
while ! grep -q "pisco cont done" logs/pipeline_pisco_cont.log 2>/dev/null; do
  for p in $(ps -eo pid,args | awk '/pisco_webqa5.py/ && /pisco_gold_fresh/ && /--lora/ && !/awk/ {print $1}'); do
    kill $p && echo "[$(date '+%F %T')] stopped Fresh eval $p"
  done
  sleep 15
done
