#!/bin/bash
# Control column for tab:main2: Swap-Org (the same passages and questions before substitution; gold = the original
# answer) for the published compressors, same recipes as results/pisco_gold (K=50) and results/xrag_gold (lr 3, K=20).
# Data: data/processed/pisco_gold_swaporg.jsonl. Run from scripts/pipeline_lr_sweep.sh. Log: logs/pipeline_swaporg_published.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYC=${PY_PISCO:-python}; PYT=${PY_TRAIN:-python}
log() { echo "[$(date '+%F %T')] $*"; }
log "PISCO gold swaporg"
[ -f results/pisco_gold/swaporg_k50.summary.json ] || $PYC scripts/pisco_webqa5.py --data data/processed/pisco_gold_swaporg.jsonl \
  --steps 50 --snap 10 --lr 1e-2 --batch_size 16 --check 100 --out_dir results/pisco_gold --name swaporg_k50 2>&1 \
  | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters" | tail -16
log "xRAG gold swaporg"
[ -f results/xrag_gold/swaporg_lr3_k20.summary.json ] || $PYT scripts/xrag_eval.py --data data/processed/pisco_gold_swaporg.jsonl \
  --steps 20 --lr 3 --out_dir results/xrag_gold --name swaporg_lr3_k20 2>&1 | grep --line-buffered -v -i warn | tail -16
log "done"
