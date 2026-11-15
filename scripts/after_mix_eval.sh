#!/bin/bash
# Wait for the mixed recon run, then evaluate it and the original step-1400 checkpoint on both test sets.
# Results: logs/after_mix_eval.log  (detail: <ckpt>/recon_eval/*.jsonl)
cd "$(dirname "$0")/.."
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
until [ -d $M/recon_mix_from1050/final ]; do sleep 60; done
export CUDA_VISIBLE_DEVICES=2
for ck in $M/recon/step-1400 $M/recon_mix_from1050/final; do
  for spec in "data/processed/finefineweb_test.jsonl finefineweb_test 0" "data/processed/pisco_qca_test.jsonl wikipedia_test 2000"; do
    set -- $spec
    n=""; [ "$3" != 0 ] && n="--n $3"
    echo "== $ck  $2"
    ${PY_TRAIN:-python} scripts/recon_eval.py --ckpt $ck --data $1 --name $2 $n 2>&1 | grep -E "^ALL|passages"
  done
done
echo done
