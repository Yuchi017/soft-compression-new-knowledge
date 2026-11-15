#!/bin/bash
# Table 4 with the cheaper PISCO refinement chosen on the 200 Web QA tuning questions (results/pisco_lr): lr 3e-2,
# K=10 (snapshot at 5), instead of lr 1e-2, K=50 (results/pisco_gold). Raw passage / closed-book already measured.
# Log: logs/pipeline_pisco_k10.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYC=${PY_PISCO:-python}
log() { echo "[$(date '+%F %T')] $*"; }
for n in swap webqa nqswap fresh swaporg; do
  log "$n"
  [ -f results/pisco_gold/${n}_lr3e-2_k10.summary.json ] || $PYC scripts/pisco_webqa5.py --data data/processed/pisco_gold_$n.jsonl \
    --steps 10 --snap 5 --lr 3e-2 --batch_size 16 --check 0 --no_text --out_dir results/pisco_gold --name ${n}_lr3e-2_k10 2>&1 \
    | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters" | tail -3
done
log "pisco k10 done"
