#!/bin/bash
# PISCO top-5 on Fresh (gold + 4 BM25 distractors, scripts/build_fresh5.py), K=50 (snapshot K=10), as Web QA's
# webqa5v2_n1000_k50. xRAG's top 1 = the gold passage (results/xrag_gold/fresh_lr3_k20). Log: logs/pisco_fresh5.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1
${PY_PISCO:-python} scripts/pisco_webqa5.py --data data/processed/fresh5_test.jsonl \
  --batch_size 4 --check 100 --lr 1e-2 --steps 50 --snap 10 --name fresh5_k50 2>&1 \
  | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters"
