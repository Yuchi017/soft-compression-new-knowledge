#!/bin/bash
# No-compression reference: the untouched Qwen3.5-4B reads each passage and is asked to repeat it, on the same fixed
# qca / finefineweb test files as the compressed models (reconstruction upper bound). Results: ckpt/Qwen3.5-4B_Qwen3.5-4B/uncompressed/recon_eval/. Log: logs/uncompressed.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-2}
PY=${PY_TRAIN:-python}
OUT=ckpt/Qwen3.5-4B_Qwen3.5-4B/uncompressed
D=data/processed
ev() { $PY scripts/recon_eval.py --uncompressed Qwen/Qwen3.5-4B --ckpt $OUT "$@"; }
ev --data $D/pisco_qca_test1000.jsonl --name qca_test &
ev --data $D/finefineweb_test1000.jsonl --name finefineweb_test &
wait
echo "[$(date '+%F %T')] done"
