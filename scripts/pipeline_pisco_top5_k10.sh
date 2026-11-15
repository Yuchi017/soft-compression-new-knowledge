#!/bin/bash
# PISCO top-5 (5 passages per question) with the unified refinement lr 3e-2, K=10 (snapshot at 5), replacing
# lr 1e-2, K=50 (results/pisco_webqa5/{webqa5v2_n1000,fresh5}_k50). Same rows; raw / closed-book already measured.
# batch 4 (8 ran out of memory on 2026-11-04). The 392 self-contained Web QA subset is read off the 1000 as before. Log: logs/pipeline_pisco_top5_k10.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYC=${PY_PISCO:-python}; O=results/pisco_webqa5
log() { echo "[$(date '+%F %T')] $*"; }
log "webqa top-5"
[ -f $O/webqa5v2_n1000_lr3e-2_k10.summary.json ] || $PYC scripts/pisco_webqa5.py --data data/processed/webqa5v2_test.jsonl --n 1000 --seed 0 \
  --steps 10 --snap 5 --lr 3e-2 --batch_size 4 --check 0 --no_text --out_dir $O --name webqa5v2_n1000_lr3e-2_k10 2>&1 | grep -E "^1000/|Error" | tail -2
log "fresh top-5"
[ -f $O/fresh5_lr3e-2_k10.summary.json ] || $PYC scripts/pisco_webqa5.py --data data/processed/fresh5_test.jsonl \
  --steps 10 --snap 5 --lr 3e-2 --batch_size 4 --check 0 --no_text --out_dir $O --name fresh5_lr3e-2_k10 2>&1 | grep -E "^914/|Error" | tail -2
log "pisco top5 k10 done"
