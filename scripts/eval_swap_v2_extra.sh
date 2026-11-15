#!/bin/bash
# swap v2 reconstruction with 24 vectors (Sec. 3.4) and zero-shot QA on refined Wiki vectors (main table row).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
S=data/processed/qca_swap_v2_test1000.jsonl
$PY scripts/recon_eval.py --ckpt $M/recon_mem24/final --data $S --name swap2_sub 2>&1 | grep "swap2_sub ("
$PY scripts/recon_eval.py --ckpt $M/recon_mem24/final --data $S --field org_context --name swap2_org 2>&1 | grep "swap2_org ("
$PY scripts/qa_eval.py --ckpt $M/recon/step-1400 --name qca_test_refk10 --data data/processed/pisco_qca_test1000.jsonl \
  --mem_dir $M/recon/step-1400/refined_k10/qca_test 2>&1 | grep -v Warning | tail -1
echo done
