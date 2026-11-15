#!/bin/bash
# Decide on the D_R / D_cont design with VAL (500 = the rows refined in qa_D_distill_from1400/final/refined_k10/val),
# not with the test sets. D_cont waits until its training is done.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B; V=data/processed/pisco_qca_val500.jsonl; R=$M/qa_D_distill_from1400/final/refined_k10/val
qa() { [ -f $1/qa_eval/$2.summary.json ] || $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $V ${3:+--mem_dir $3} 2>&1 | grep -v Warning | tail -1; }
qa $M/qa_D_distill_from1400/final val500
qa $M/qa_D_distill_from1400/final val500_refk10 $R
qa $M/qa_DR_distill/final val500_refk10 $R
until [ -d $M/qa_Dcont_distill/final ]; do sleep 30; done
qa $M/qa_Dcont_distill/final val500
qa $M/qa_Dcont_distill/final val500_refk10 $R
