#!/bin/bash
# A/B: what does refinement restore in PISCO's vectors? Base-Mistral rewrites of the gold passage before / after
# refinement (K=10, 50; same recipe as results/pisco_gold) on Swap (substituted entity kept? original leaked?) and
# Fresh (2026 answer kept?), per passage, to join with the QA outcomes of results/pisco_gold/{swap,fresh}_k50.
# Log: logs/pipeline_pisco_entity.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1
log() { echo "[$(date '+%F %T')] $*"; }
# (run as a step of scripts/pipeline_newdata_train.sh)
log "first: ICAE pilot and lr sweep (scripts/pipeline_icae.sh)"; bash scripts/pipeline_icae.sh > logs/pipeline_icae.log 2>&1
log "first: data-scaling runs (scripts/pipeline_newdata_scale.sh)"; bash scripts/pipeline_newdata_scale.sh
for t in swap fresh; do
  log "$t"
  ${PY_PISCO:-python} scripts/pisco_recon_k.py --data data/processed/pisco_gold_$t.jsonl \
    --n 0 --ks 10,50 --dump --name gold_$t 2>&1 | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters"
done
log done
