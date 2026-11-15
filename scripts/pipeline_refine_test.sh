#!/bin/bash
# per-passage refinement on the fixed test sets (compressor start, steps 0/10/30): answer swaps first, then qca_test
cd "$(dirname "$0")/.." || exit 1
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
R="--ckpt $M/recon/step-1400 --qa_ckpt $M/qa_C_from1400/final --init compressor --steps 0,10,30 --n 1000"
for t in "swap_sub data/processed/qca_swap_test1000.jsonl" "qca_test data/processed/pisco_qca_test1000.jsonl"; do
  set -- $t
  echo "[$(date '+%F %T')] $1"
  CUDA_VISIBLE_DEVICES=1 $PY scripts/refine_eval.py $R --data $2 --name test_$1 2>&1 | grep -v "Warning\|Loading weights" | tail -8
done
echo "[$(date '+%F %T')] refine test done"
