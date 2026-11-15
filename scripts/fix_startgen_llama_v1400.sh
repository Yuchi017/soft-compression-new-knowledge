#!/bin/bash
# The first cell of the Llama start x generator grid (Frozen-Gen reader on the unrefined step-1400 vectors) failed on
# 2026-11-05: Llama's recon/step-1400 had no refined_k0 store (KeyError on the first id). Dump the unrefined vectors and
# rerun that cell, after the 4-vector runs. Log: logs/fix_startgen_llama_v1400.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct; R=$M/recon/step-1400; FB=$M/qa_B_distill_from1400/final
T=data/processed/pisco_qca_test1000.jsonl
while ! grep -q "mem4 bd exited" logs/wait_todo_then_mem4.log 2>/dev/null; do sleep 60; done
[ -f $R/refined_k0/qca_test/meta.json ] || $PY scripts/dump_vectors.py $R $T $R/refined_k0/qca_test 2>&1 | grep -E "stored|Error"
[ -f $FB/qa_eval/qca_test_v1400.summary.json ] || $PY scripts/qa_eval.py --ckpt $FB --name qca_test_v1400 --data $T \
  --mem_dir $R/refined_k0/qca_test 2>&1 | grep -v Warning | tail -1
echo "[$(date '+%F %T')] fix done"
