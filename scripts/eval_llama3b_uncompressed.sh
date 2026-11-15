#!/bin/bash
# Is Llama-3.2-3B-Instruct strong enough as a second backbone? Uncompressed (upper bound) and closed-book QA on Wiki
# and swap v2, same prompts as for Qwen3.5-4B.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
B=unsloth/Llama-3.2-3B-Instruct
U=ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct/uncompressed
T=data/processed/pisco_qca_test1000.jsonl
S=data/processed/qca_swap_v2_test1000.jsonl
$PY scripts/qa_eval.py --ckpt $U --uncompressed $B --name qca_test --data $T 2>&1 | grep -v Warning | tail -1
$PY scripts/qa_eval.py --ckpt $U --uncompressed $B --name swap2_sub --data $S 2>&1 | grep -v Warning | tail -1
$PY scripts/qa_eval.py --ckpt $U --uncompressed $B --name swap2_org --data $S --field org_context 2>&1 | grep -v Warning | tail -1
$PY scripts/closed_book.py --backbone $B --data $T --name qca_test 2>&1 | grep -v Warning | tail -1
$PY scripts/closed_book.py --backbone $B --data $S --name swap2_org --field org_context 2>&1 | grep -v Warning | tail -1
echo done
