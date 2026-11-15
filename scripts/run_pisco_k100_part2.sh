#!/bin/bash
# PISCO K up to 100, Web QA v1 (dev): questions 101-200 of the seeded sample (1-100: webqa5v1_n100_k100), then the
# masked-loss refinement pipeline.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while kill -0 1452190 2>/dev/null; do sleep 30; done
echo "[$(date '+%F %T')] PISCO K100, questions 101-200"
${PY_PISCO:-python} scripts/pisco_webqa5.py --n 200 --start 100 --batch_size 4 --check 0 --no_text \
  --lr 1e-2 --steps 100 --snap 10,30,50 --name webqa5v1_q101-200_k100 2>&1 | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters"
echo "[$(date '+%F %T')] masked-loss refinement"
sed -i 's/^while kill -0 .*//' scripts/pipeline_refine_masked.sh
bash scripts/pipeline_refine_masked.sh > logs/pipeline_refine_masked.log 2>&1
echo "[$(date '+%F %T')] done"
