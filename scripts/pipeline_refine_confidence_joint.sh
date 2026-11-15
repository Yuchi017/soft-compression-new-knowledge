#!/bin/bash
# scripts/pipeline_refine_confidence.sh for the PISCO-like reader (Joint, qa_D_distill_from1400) on Wiki, Swap-Sub,
# Web QA and Fresh, K=10 vectors refined with the original generator. No distortion / readout split (the original
# generator cannot rewrite these vectors). Outputs reader_margin/conf_<set>{,_refk10}.jsonl (reader_margin/<set>.jsonl
# are older runs without ent1). Waits for scripts/pipeline_refine_confidence_new.sh. Forward passes only.
# Progress: logs/pipeline_refine_confidence_joint.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
D=$M/qa_D_distill_from1400/final
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 2769017 2>/dev/null; do sleep 30; done
for t in "qca_test data/processed/pisco_qca_test1000.jsonl" "swap2_sub data/processed/qca_swap_v2_test1000.jsonl" \
         "webqa2n1000 data/processed/webqa5v2_test1000.jsonl" "fresh1000 data/processed/fresh_test1000.jsonl"; do
  set -- $t
  log "$1 unrefined"
  $PY scripts/reader_margin.py --ckpt $D --data $2 --name conf_$1 2>&1 | grep --line-buffered -v Warning | tail -1
  log "$1 refined"
  $PY scripts/reader_margin.py --ckpt $D --data $2 --name conf_$1_refk10 --mem_dir $D/refined_k10/$1 2>&1 \
    | grep --line-buffered -v Warning | tail -1
  $PY scripts/refine_confidence.py --name joint_$1 --qa $D/qa_eval/$1 --margin $D/reader_margin/conf_$1 \
    --upper $M/uncompressed/qa_eval/$1.jsonl
done
log "done"
