#!/bin/bash
# PISCO (released checkpoint) on our gold-passage sets, after Part 2 (pipeline_part2.sh, PopQA last): does a fully
# trained compressor also follow memory on substituted passages, and does refinement help? Same recipe as Part 2
# (K=50, lr 1e-2, answers also at K=10), 1 passage per question, whole-word match + leak (original answer given).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYC=${PY_PISCO:-python}
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 1001874 2>/dev/null || kill -0 769506 2>/dev/null; do sleep 60; done
log "PISCO overlap (CPU, adds PopQA)"
$PYC scripts/pisco_overlap.py 2>&1 | grep -v parquet
for name in swap nqswap webqa; do
  log "PISCO gold $name"
  [ -f results/pisco_gold/${name}_k50.summary.json ] || $PYC scripts/pisco_webqa5.py --data data/processed/pisco_gold_$name.jsonl \
    --steps 50 --snap 10 --lr 1e-2 --batch_size 16 --check 100 --out_dir results/pisco_gold --name ${name}_k50 2>&1 \
    | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters" | tail -16
done
log "done"
