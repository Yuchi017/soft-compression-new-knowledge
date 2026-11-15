#!/bin/bash
# PISCO on Web QA v1 (used as dev: v2 questions will be the test): refinement learning rate 3e-2 and 1e-1,
# same 300 questions as webqa5v1_n300 (lr 1e-2); upper bound / closed-book not repeated.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for lr in 3e-2 1e-1; do
  echo "[$(date '+%F %T')] lr $lr"
  ${PY_PISCO:-python} scripts/pisco_webqa5.py --n 300 --batch_size 4 --check 100 --no_text \
    --lr $lr --name webqa5v1_n300_lr$lr 2>&1 | grep --line-buffered -v -i warn
done
echo "[$(date '+%F %T')] done"
