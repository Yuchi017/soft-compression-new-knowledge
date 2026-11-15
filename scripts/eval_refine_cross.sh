#!/bin/bash
# pisco_like (D) vectors refined through my_own's (C) QA-trained decoder, read by the D reader (Wiki test).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
FD=$M/qa_D_distill_from1400/final
FC=$M/qa_C_distill_from1400/final
T=data/processed/pisco_qca_test1000.jsonl
O=$FD/refined_k10_Cgen/qca_test
echo "[$(date '+%F %T')] refine"
[ -f $O/meta.json ] || $PY scripts/refine_cross.py --start_ckpt $FD --gen_ckpt $FC --data $T --out $O 2>&1 | grep -E "check|stored|Error"
echo "[$(date '+%F %T')] QA"
$PY scripts/qa_eval.py --ckpt $FD --name qca_test_refk10_Cgen --data $T --mem_dir $O 2>&1 | grep -v Warning | tail -1
echo "[$(date '+%F %T')] done"
