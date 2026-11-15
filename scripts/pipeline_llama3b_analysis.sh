#!/bin/bash
# Llama-3.2-3B-Instruct recon/step-1400: distortion analysis as for Qwen3.5-4B (recon_eval + recon_analysis on Wiki,
# FineFineWeb, swap v2 sub/org), then the Llama teacher answers for QA distillation (same 44,800 train + 500 val rows).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
B=unsloth/Llama-3.2-3B-Instruct
M=ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct
C=$M/recon/step-1400
D=data/processed
S=$D/qca_swap_v2_test1000.jsonl
A=$D/qa_teacher_Llama-3.2-3B-Instruct
log() { echo "[$(date '+%F %T')] $*"; }
re() {  # name data [field]
  [ -f $C/recon_eval/$1.summary.json ] || $PY scripts/recon_eval.py --ckpt $C --data $2 --name $1 ${3:+--field $3} 2>&1 | grep "$1 ("
}
log reconstruction
re qca_test $D/pisco_qca_test1000.jsonl
re finefineweb_test $D/finefineweb_test1000.jsonl
re swap2_sub $S
re swap2_org $S org_context
log analysis
for t in qca_test finefineweb_test; do
  $PY scripts/recon_analysis.py --test $t --label llama3b-step-1400 --tag _llama3b $C 2>&1 | tail -3
done
log teacher
[ -f ${A}_train44800.jsonl ] || $PY scripts/qa_teacher.py --backbone $B --data $D/pisco_qca_train.jsonl --n 44800 \
  --batch_size 16 --out ${A}_train44800.jsonl 2>&1 | grep -v -i warn | tail -2
[ -f ${A}_val500.jsonl ] || $PY scripts/qa_teacher.py --backbone $B --data $D/pisco_qca_val.jsonl --n 500 \
  --batch_size 16 --out ${A}_val500.jsonl 2>&1 | grep -v -i warn | tail -2
cat ${A}_train44800.jsonl ${A}_val500.jsonl > ${A}_train44800_val500.jsonl
log done
