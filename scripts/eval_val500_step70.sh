#!/bin/bash
# val500 at the intermediate checkpoint (step-70) of D_R and D_cont; final = step-140 is in logs/eval_val500_DR.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
V=data/processed/pisco_qca_val500.jsonl
R=$M/qa_D_distill_from1400/final/refined_k10/val
$PY scripts/qa_eval.py --ckpt $M/qa_DR_distill/step-70 --name val500_refk10 --data $V --mem_dir $R 2>&1 | tail -1
$PY scripts/qa_eval.py --ckpt $M/qa_Dcont_distill/step-70 --name val500 --data $V 2>&1 | tail -1
$PY scripts/qa_eval.py --ckpt $M/qa_Dcont_distill/step-70 --name val500_refk10 --data $V --mem_dir $R 2>&1 | tail -1
