#!/bin/bash
# Start scripts/pipeline_seeds.sh once GPU 1 has been free (<1 GB used) for 10 consecutive minutes.
# GPU 1 was taken by another user's vLLM engine on 2026-11-06. Log: logs/wait_gpu1_then_seeds.log
cd "$(dirname "$0")/.."
free=0
while [ $free -lt 10 ]; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
  if [ "$used" -lt 1000 ]; then free=$((free+1)); else free=0; fi
  sleep 60
done
echo "[$(date '+%F %T')] GPU 1 free, starting seeds"
scripts/pipeline_seeds.sh > logs/pipeline_seeds.log 2>&1
echo "[$(date '+%F %T')] seeds exited"
