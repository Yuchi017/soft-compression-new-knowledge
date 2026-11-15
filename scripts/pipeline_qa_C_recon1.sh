#!/bin/bash
# my_own (setup C) QA training that keeps reconstruction: loss = QA + 1.0 x reconstruction from the same vectors
# (--recon_weight 1). Same data / steps / LR as qa_C_distill_from1400. Starts after the dec-cell training of
# scripts/pipeline_qa_C_reconvariants.sh; that pipeline is restarted afterwards (it skips finished steps).
# qca_test: QA (original vectors), QA (vectors refined with the original generator), the QA generator's own
# reconstruction, and QA with vectors refined through the QA generator itself.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
D=data/processed
A=$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl
T=$D/pisco_qca_test1000.jsonl
Q=$M/qa_C_distill_recon1_from1400
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 3314519 2>/dev/null; do sleep 60; done  # dec-cell training of pipeline_qa_C_reconvariants
log train $Q
[ -d $Q/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup C --init $M/recon/step-1400 --n_train 44800 \
  --max_steps 350 --eval_steps 70 --save_steps 70 --answers $A --recon_weight 1.0 --out $Q \
  > logs/Qwen3.5-4B_Qwen3.5-4B_qa_C_distill_recon1_from1400.log 2>&1
[ -d $Q/final ] || { log "training failed, abort"; exit 1; }
grep -oE "\[step [0-9]+\] QA Match on [0-9]+ val rows: [0-9.]+" logs/Qwen3.5-4B_Qwen3.5-4B_qa_C_distill_recon1_from1400.log | tr '\n' ' '; echo
$PY scripts/qa_eval.py --ckpt $Q/final --name qca_test --data $T 2>&1 | tail -1
$PY scripts/qa_eval.py --ckpt $Q/final --name qca_test_refk10 --data $T --mem_dir $M/recon/step-1400/refined_k10/qca_test 2>&1 | tail -1
log the QA generator rewrites the passage
$PY scripts/recon_eval.py --ckpt $Q/final --data $T --name qca_test_qagen 2>&1 | grep "qca_test_qagen ("
log refine through the QA generator itself
[ -f $Q/final/refined_k10_own/qca_test/meta.json ] || $PY scripts/refine_dump.py --ckpt $Q/final --data $T --steps 10 \
  --batch_size 16 --shard_size 1008 --check 200 --out $Q/final/refined_k10_own/qca_test 2>&1 | grep -E "check|Error"
$PY scripts/qa_eval.py --ckpt $Q/final --name qca_test_refk10_own --data $T --mem_dir $Q/final/refined_k10_own/qca_test 2>&1 | tail -1
log done
