#!/bin/bash
# Answerability filter over several datasets on one GPU. Progress: logs/run_answerability.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${1:-2}
for d in ${DATASETS:-nq triviaqa_test pisco_qca}; do
  echo "[$(date '+%F %T')] $d"
  python scripts/answerability.py --data $d > logs/answerability_$d.log 2>&1 || echo "FAILED $d"
  grep -E "^$d:" logs/answerability_$d.log
done
echo "[$(date '+%F %T')] done"
