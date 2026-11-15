#!/bin/bash
# PISCO K sweep on Web QA v2 (5 passages), 200 random questions (seed 0), answers at K=10, 30, 50, 100;
# then the own-model K sweep and masked-loss refinement (scripts/pipeline_refine_masked.sh).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[$(date '+%F %T')] PISCO K sweep, Web QA v2, 200 questions"
${PY_PISCO:-python} scripts/pisco_webqa5.py --data data/processed/webqa5v2_test.jsonl --n 200 \
  --batch_size 4 --check 0 --no_text --lr 1e-2 --steps 100 --snap 10,30,50 --name webqa5v2_n200_k100 2>&1 \
  | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters"
echo "[$(date '+%F %T')] own K sweep + masked-loss refinement"
sed -i 's/^while kill -0 .*//' scripts/pipeline_refine_masked.sh
bash scripts/pipeline_refine_masked.sh > logs/pipeline_refine_masked.log 2>&1
echo "[$(date '+%F %T')] done"
