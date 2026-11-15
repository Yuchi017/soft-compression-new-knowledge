#!/bin/bash
# PISCO reconstruction along the refinement trajectory (lr 1e-2), then the masked-loss refinement
# (scripts/pipeline_refine_masked.sh; its K sweep part is already done and skipped).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[$(date '+%F %T')] PISCO reconstruction F1 per K, lr 1e-2, 100 gold passages"
${PY_PISCO:-python} scripts/pisco_recon_k.py --n 100 --lr 1e-2 --name webqa5v2_n100 2>&1 \
  | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters"
echo "[$(date '+%F %T')] masked-loss refinement"
sed -i 's/^while kill -0 .*//' scripts/pipeline_refine_masked.sh
bash scripts/pipeline_refine_masked.sh > logs/pipeline_refine_masked.log 2>&1
echo "[$(date '+%F %T')] done"
