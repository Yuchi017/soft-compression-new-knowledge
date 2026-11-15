#!/bin/bash
# base PISCO on NQ dev (step 0 of the continued-training curves) failed on 2026-11-04 (--steps 0 bug, fixed in
# pisco_webqa5.py). Rerun once the best-of-random control is done (small job, next to the Qwen lr sweep).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while ! grep -q "random best-of done" logs/pipeline_random_bestof.log 2>/dev/null; do sleep 120; done
[ -f results/pisco_cont/base_nqdev.summary.json ] || ${PY_PISCO:-python} scripts/pisco_webqa5.py \
  --data data/processed/pisco_gold_nqdev1000.jsonl --steps 0 --batch_size 16 --check 0 --out_dir results/pisco_cont --name base_nqdev 2>&1 | tail -2
echo "[$(date '+%F %T')] base nqdev done"
