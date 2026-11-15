#!/bin/bash
# scripts/pipeline_refine_confidence.sh on new data: Web QA (gold passage) and Fresh. Recon-Comp reader
# (qa_C_distill_from1400), K=10 refined vectors. Web QA first needs the start vectors' reconstruction (answer_kept).
# Forward passes only. Progress: logs/pipeline_refine_confidence_new.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
C=$M/qa_C_distill_from1400/final
REC=$M/recon/step-1400
log() { echo "[$(date '+%F %T')] $*"; }
[ -f $REC/recon_eval/webqa2n1000.jsonl ] || { log "webqa2n1000 reconstruction";
  $PY scripts/recon_eval.py --ckpt $REC --data data/processed/webqa5v2_test1000.jsonl --name webqa2n1000 2>&1 \
    | grep --line-buffered -v Warning | tail -1; }
for t in "webqa2n1000 data/processed/webqa5v2_test1000.jsonl" "fresh1000 data/processed/fresh_test1000.jsonl"; do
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
