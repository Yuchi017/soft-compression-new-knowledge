#!/bin/bash
# reconstruction from the refined (K=10) vectors of the three test sets, for the per-question distortion analysis
cd "$(dirname "$0")/.."
PY=${PY_TRAIN:-python}
C=ckpt/Qwen3.5-4B_Qwen3.5-4B/recon/step-1400
O=$C/refined_k10
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1
$PY scripts/recon_eval.py --ckpt $C --data data/processed/pisco_qca_test1000.jsonl --mem_dir $O/qca_test --name qca_test_refk10
$PY scripts/recon_eval.py --ckpt $C --data data/processed/qca_swap_test1000.jsonl --mem_dir $O/swap_sub --name swap_sub_refk10
$PY scripts/recon_eval.py --ckpt $C --data data/processed/qca_swap_test1000.jsonl --mem_dir $O/swap_org --field org_context --name swap_org_refk10
