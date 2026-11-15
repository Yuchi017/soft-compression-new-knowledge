#!/bin/bash
# 2026-11-11: A+B (gradient alignment) after pipeline_geometry_1111 finishes. Seed pipeline is held
# (scripts/pipeline_seeds_v2.sh.hold) and runs last, by hand. Log: logs/pipeline_gradalign_1111.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
while kill -0 3120009 2>/dev/null; do sleep 30; done
for s in swap2_sub webqa2n1000 qca_test; do
  echo "[$(date '+%F %T')] grad_align $s"
  [ -f results/grad_align/$s.summary.json ] || $PY scripts/grad_align.py --set $s 2>&1 | grep -v -E "Warning|Fetching|^[0-9]+/" | tail -3
done
echo "[$(date '+%F %T')] grad_align done"
