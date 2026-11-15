#!/bin/bash
# Does refinement make the reader read more certainly? Recon-Comp reader (qa_C_distill_from1400) on Wiki and
# Swap-Sub, teacher-forced scores without / with the K=10 refined vectors (scripts/reader_margin.py), then the join
# with QA outcomes (scripts/refine_confidence.py). Forward passes only, no training. NOT YET RUN (waiting for the
# user's go-ahead and a free GPU 1). Progress: logs/pipeline_refine_confidence.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
C=$M/qa_C_distill_from1400/final
REC=$M/recon/step-1400
log() { echo "[$(date '+%F %T')] $*"; }
for t in "qca_test data/processed/pisco_qca_test1000.jsonl" "swap2_sub data/processed/qca_swap_v2_test1000.jsonl"; do
  set -- $t
  log "$1 unrefined"
  $PY scripts/reader_margin.py --ckpt $C --data $2 --name $1 2>&1 | grep --line-buffered -v Warning | tail -1
  log "$1 refined"
  $PY scripts/reader_margin.py --ckpt $C --data $2 --name $1_refk10 --mem_dir $REC/refined_k10/$1 2>&1 \
    | grep --line-buffered -v Warning | tail -1
  $PY scripts/refine_confidence.py --name $1 --qa $C/qa_eval/$1 --margin $C/reader_margin/$1 \
    --recon $REC/recon_eval/$1.jsonl --upper $M/uncompressed/qa_eval/$1.jsonl
done
log "done"
