#!/bin/bash
# PISCO refinement learning rate (needed before PISCO continued training): can a larger lr reach the K=50 gain in
# fewer steps? Gold passage, the 200 Web QA tuning questions (data/processed/pisco_gold_webqa_tune200.jsonl, the
# same 200 used to pick PISCO's recipe), lr {1e-2, 2e-2, 3e-2, 5e-2, 1e-1}, answers after K = 5, 10, 20, 30 and 50.
# Log: logs/pipeline_pisco_lr.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYC=${PY_PISCO:-python}
for lr in 1e-2 2e-2 3e-2 5e-2 1e-1; do
  echo "[$(date '+%F %T')] lr $lr"
  [ -f results/pisco_lr/webqa_tune200_lr$lr.summary.json ] || $PYC scripts/pisco_webqa5.py --data data/processed/pisco_gold_webqa_tune200.jsonl \
    --steps 50 --snap 5,10,20,30 --lr $lr --batch_size 16 --check 0 --out_dir results/pisco_lr --name webqa_tune200_lr$lr 2>&1 \
    | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters" | tail -6
done
echo "[$(date '+%F %T')] pisco lr done"
