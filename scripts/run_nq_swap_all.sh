#!/bin/bash
# Re-run NQ-Swap (fixed original-context keying) for all methods. Progress: logs/run_nq_swap_all.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${1:-1}
for m in ${METHODS:-closed_book raw pisco oscar}; do
  echo "[$(date '+%F %T')] nq_swap/$m"
  ${PY_PISCO:-python} scripts/run_nq_swap.py --method $m > logs/nq_swap_$m.log 2>&1 || echo "FAILED $m"
  grep -E "^$m:" logs/nq_swap_$m.log
done
echo "[$(date '+%F %T')] done"
