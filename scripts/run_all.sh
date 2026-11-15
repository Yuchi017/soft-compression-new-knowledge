#!/bin/bash
# Full accuracy runs (shared truncation, max_new_tokens 128) on one GPU. Progress: logs/run_all.log
# usage: setsid nohup scripts/run_all.sh <gpu> > logs/run_all.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${1:-1}
PY=${PY_PISCO:-python}
for data in nq nq_swap; do
  for m in closed_book raw pisco oscar; do
    echo "[$(date '+%F %T')] $data/$m"
    $PY scripts/run_$data.py --method $m > logs/${data}_$m.log 2>&1 || echo "FAILED $data/$m (see logs/${data}_$m.log)"
    grep -E "^$m:" logs/${data}_$m.log
  done
done
echo "[$(date '+%F %T')] done"
