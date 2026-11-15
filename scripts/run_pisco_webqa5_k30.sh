#!/bin/bash
# PISCO on Web QA v1 (dev): refinement lr 1e-2 up to K=30, answering at K=10, 20, 30; same 300 questions.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[$(date '+%F %T')] start"
${PY_PISCO:-python} scripts/pisco_webqa5.py --n 300 --batch_size 4 --check 100 --no_text \
  --lr 1e-2 --steps 30 --snap 10,20 --name webqa5v1_n300_k30 2>&1 | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters"
echo "[$(date '+%F %T')] done"
