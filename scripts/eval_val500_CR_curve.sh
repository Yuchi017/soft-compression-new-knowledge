#!/bin/bash
# val500 curve of C (original / refined val vectors) and R (refined) at every saved step: is R's retraining sound?
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
V=data/processed/pisco_qca_val500.jsonl
RV=$M/recon/step-1400/refined_k10/val
for s in 70 140 210 280 350; do
  $PY scripts/qa_eval.py --ckpt $M/qa_C_distill_from1400/step-$s --name val500 --data $V 2>&1 | tail -1
  $PY scripts/qa_eval.py --ckpt $M/qa_C_distill_from1400/step-$s --name val500_refk10 --data $V --mem_dir $RV 2>&1 | tail -1
  $PY scripts/qa_eval.py --ckpt $M/qa_R_distill_from1400/step-$s --name val500_refk10 --data $V --mem_dir $RV 2>&1 | tail -1
done
