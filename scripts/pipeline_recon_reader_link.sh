#!/bin/bash
# Question-by-question link between what refinement restores in the reconstruction and what the reader gains.
# Recon-Comp (qa_C_distill_from1400) and PISCO-like (qa_D_distill_from1400) on Wiki, Swap-Sub, Web QA and Fresh:
# scripts/recon_signal.py (original generator = recon/step-1400 decoder) then scripts/recon_reader_link.py with the
# reader scores of scripts/pipeline_refine_confidence{,_new,_joint}.sh. Forward passes only.
# Progress: logs/pipeline_recon_reader_link.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
REC=$M/recon/step-1400
C=$M/qa_C_distill_from1400/final
D=$M/qa_D_distill_from1400/final
log() { echo "[$(date '+%F %T')] $*"; }
for t in "qca_test data/processed/pisco_qca_test1000.jsonl" "swap2_sub data/processed/qca_swap_v2_test1000.jsonl --swap" \
         "webqa2n1000 data/processed/webqa5v2_test1000.jsonl" "fresh1000 data/processed/fresh_test1000.jsonl"; do
  set -- $t
  log "$1 Recon-Comp"
  $PY scripts/recon_signal.py --gen_ckpt $REC --start_ckpt $REC --mem_dir $REC/refined_k10/$1 --data $2 \
    --name rc_$1 $3 2>&1 | grep --line-buffered -viE "warn|Loading" | tail -1
  $PY scripts/recon_reader_link.py --name rc_$1 --signal results/recon_signal/rc_$1.jsonl \
    --margin $C/reader_margin/$1 --qa $C/qa_eval/$1
  log "$1 PISCO-like"
  $PY scripts/recon_signal.py --gen_ckpt $REC --start_ckpt $D --mem_dir $D/refined_k10/$1 --data $2 \
    --name joint_$1 $3 2>&1 | grep --line-buffered -viE "warn|Loading" | tail -1
  $PY scripts/recon_reader_link.py --name joint_$1 --signal results/recon_signal/joint_$1.jsonl \
    --margin $D/reader_margin/conf_$1 --qa $D/qa_eval/$1
done
log "done"
