#!/bin/bash
# after the QA probe (pipeline_qa.sh): smoke test, then per-passage refinement on 100 qca val passages, two starts
cd "$(dirname "$0")/.." || exit 1
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
until grep -q "qa tests done\|abort" logs/pipeline_qa.log 2>/dev/null; do sleep 60; done
[ -d $M/qa_C_from1400/final ] || { echo "no qa_C ckpt, abort"; exit 1; }
R="--ckpt $M/recon/step-1400 --qa_ckpt $M/qa_C_from1400/final --data data/processed/pisco_qca_val.jsonl"
echo "[$(date '+%F %T')] smoke"
CUDA_VISIBLE_DEVICES=1 $PY scripts/refine_eval.py $R --n 4 --batch_size 4 --steps 0,2 --name smoke 2>&1 | grep -v Warning | tail -6 || exit 1
for init in compressor random; do
  echo "[$(date '+%F %T')] val100 $init"
  CUDA_VISIBLE_DEVICES=1 $PY scripts/refine_eval.py $R --n 100 --init $init --steps 0,10,30,100,300 --name val100_$init 2>&1 | grep -v Warning | tail -12
done
echo "[$(date '+%F %T')] refine done"
