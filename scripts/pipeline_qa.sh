#!/bin/bash
# wait for the setup-C QA training (pid 1406142), then run the QA probe on all three models
cd "$(dirname "$0")/.." || exit 1
while kill -0 1406142 2>/dev/null; do sleep 60; done
echo "[$(date '+%F %T')] training finished"
[ -d ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_C_from1400/final ] || { echo "no final ckpt, abort"; exit 1; }
GPU=1 bash scripts/run_qa_tests.sh uncompressed zeroshot qa_C
