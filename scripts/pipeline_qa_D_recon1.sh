#!/bin/bash
# pisco_like (setup D) QA training that keeps reconstruction: loss = QA + 1.0 x reconstruction from the same vectors
# (--recon_weight 1). Same data / steps / LR as qa_D_distill_from1400. D trains the compressor too, so its vectors
# are refined from its own compressor output (as in scripts/pipeline_qa_D.sh).
# qca_test: QA (D vectors), QA (refined with the original generator), the QA generator's own reconstruction, and QA with vectors refined through the QA generator itself.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
D=data/processed
A=$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl
T=$D/pisco_qca_test1000.jsonl
Q=$M/qa_D_distill_recon1_from1400
F=$Q/final
log() { echo "[$(date '+%F %T')] $*"; }
log train $Q
[ -d $F ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup D --init $M/recon/step-1400 --n_train 44800 \
  --max_steps 350 --eval_steps 70 --save_steps 70 --answers $A --recon_weight 1.0 --out $Q \
  > logs/Qwen3.5-4B_Qwen3.5-4B_qa_D_distill_recon1_from1400.log 2>&1
[ -d $F ] || { log "training failed, abort"; exit 1; }
grep -oE "\[step [0-9]+\] QA Match on [0-9]+ val rows: [0-9.]+" logs/Qwen3.5-4B_Qwen3.5-4B_qa_D_distill_recon1_from1400.log | tr '\n' ' '; echo
qa() {  # name data [mem_dir]
  [ -f $F/qa_eval/$1.summary.json ] && { echo "skip $1"; return; }
  $PY scripts/qa_eval.py --ckpt $F --name $1 --data $2 ${3:+--mem_dir $3} 2>&1 | grep -v Warning | tail -1
}
ref() {  # out_name data [extra args]
  [ -f $F/$1/meta.json ] || $PY scripts/refine_dump.py --ckpt $F --data $2 --steps 10 --batch_size 16 --shard_size 1008 \
    --check 200 --out $F/$1 "${@:3}" 2>&1 | grep -E "check|Error"
}
log QA, D vectors
qa qca_test $T
log refine with the original generator, K=10
ref refined_k10/qca_test $T --original_generator
qa qca_test_refk10 $T $F/refined_k10/qca_test
log the QA generator rewrites the passage
$PY scripts/recon_eval.py --ckpt $F --data $T --name qca_test_qagen 2>&1 | grep "qca_test_qagen ("
log refine through the QA generator itself
ref refined_k10_own/qca_test $T
qa qca_test_refk10_own $T $F/refined_k10_own/qca_test
log done
