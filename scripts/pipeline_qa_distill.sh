#!/bin/bash
# Distillation version of qa_C / qa_R (setup C, compressor frozen, decoder LoRA trained from recon/step-1400):
# target = the uncompressed generator's own answer (scripts/qa_teacher.py) instead of the gold answer, so the
# upper bound (uncompressed qa_eval) and the students answer in the same style. Everything else as qa_C / qa_R.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
O=$M/recon/step-1400/refined_k10
D=data/processed
A=$D/qa_teacher_Qwen3.5-4B
log() { echo "[$(date '+%F %T')] $*"; }
log teacher
[ -f ${A}_train44800.jsonl ] || $PY scripts/qa_teacher.py --data $D/pisco_qca_train.jsonl --n 44800 --batch_size 16 --out ${A}_train44800.jsonl 2>&1 | grep -v -i warn
[ -f ${A}_val500.jsonl ] || $PY scripts/qa_teacher.py --data $D/pisco_qca_val.jsonl --n 500 --batch_size 16 --out ${A}_val500.jsonl 2>&1 | grep -v -i warn
cat ${A}_train44800.jsonl ${A}_val500.jsonl > ${A}_train44800_val500.jsonl
for v in C R; do
  out=$M/qa_${v}_distill_from1400
  extra=""; [ $v = R ] && extra="--mem_dir $O"
  log train $out
  [ -d $out/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup C --init $M/recon/step-1400 --n_train 44800 \
      --max_steps 350 --eval_steps 70 --save_steps 70 --answers ${A}_train44800_val500.jsonl $extra --out $out \
      > logs/Qwen3.5-4B_Qwen3.5-4B_qa_${v}_distill_from1400.log 2>&1
  [ -d $out/final ] || { log "training $out failed, abort"; exit 1; }
done
ev() {  # ckpt name data [mem_dir] [field]
  [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $1 $2"; return; }
  $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $3 ${4:+--mem_dir $4} ${5:+--field $5} 2>&1 | grep -v Warning | tail -1
}
log eval
QC=$M/qa_C_distill_from1400/final; QR=$M/qa_R_distill_from1400/final
ev $QC qca_test $D/pisco_qca_test1000.jsonl
ev $QC swap_sub $D/qca_swap_test1000.jsonl
ev $QC swap_org $D/qca_swap_test1000.jsonl "" org_context
for q in $QC $QR; do
  ev $q qca_test_refk10 $D/pisco_qca_test1000.jsonl $O/qca_test
  ev $q swap_sub_refk10 $D/qca_swap_test1000.jsonl $O/swap_sub
  ev $q swap_org_refk10 $D/qca_swap_test1000.jsonl $O/swap_org org_context
done
log done
