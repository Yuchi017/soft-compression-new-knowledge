#!/bin/bash
# PISCO on Web QA (5 passages, current question set v1), 300 questions; waits for the Llama fill pipeline (GPU 1).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while kill -0 4138700 2>/dev/null; do sleep 30; done
echo "[$(date '+%F %T')] start"
${PY_PISCO:-python} scripts/pisco_webqa5.py --n 300 --batch_size 4 --check 100 --name webqa5v1_n300 2>&1 | grep -v -i warn
echo "[$(date '+%F %T')] done"
