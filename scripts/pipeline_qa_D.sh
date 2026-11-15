#!/bin/bash
# Setup D (compressor AND decoder trained on QA, PISCO-style) from recon/step-1400, distillation targets, same
# data / steps as qa_C_distill. Then: QA; distortion of D's vectors for the ORIGINAL generator (vs step-1400);
# refine D's vectors (original generator's reconstruction loss, K=10) and let D's decoder answer from them.
# Starts after scripts/pipeline_qa_distill.sh (pid 2774746).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
D=data/processed
A=$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl
QD=$M/qa_D_distill_from1400
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 2774746 2>/dev/null; do sleep 60; done
[ -f $A ] || { log "no teacher answers, abort"; exit 1; }
log train $QD
[ -d $QD/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup D --init $M/recon/step-1400 --n_train 44800 \
    --max_steps 350 --eval_steps 70 --save_steps 70 --answers $A --out $QD > logs/Qwen3.5-4B_Qwen3.5-4B_qa_D_distill_from1400.log 2>&1
[ -d $QD/final ] || { log "training failed, abort"; exit 1; }
F=$QD/final
qa() {  # name data [mem_dir] [field]
  [ -f $F/qa_eval/$1.summary.json ] && { echo "skip $1"; return; }
  $PY scripts/qa_eval.py --ckpt $F --name $1 --data $2 ${3:+--mem_dir $3} ${4:+--field $4} 2>&1 | grep -v Warning | tail -1
}
log QA, D vectors
qa qca_test $D/pisco_qca_test1000.jsonl
qa swap_sub $D/qca_swap_test1000.jsonl
qa swap_org $D/qca_swap_test1000.jsonl "" org_context
log distortion: original generator rewrites from D vectors
for t in "qca_test $D/pisco_qca_test1000.jsonl context" "swap_sub $D/qca_swap_test1000.jsonl context" "swap_org $D/qca_swap_test1000.jsonl org_context"; do
  set -- $t
  [ -f $F/recon_eval/${1}_origgen.summary.json ] || $PY scripts/recon_eval.py --ckpt $F --data $2 --field $3 --name ${1}_origgen --original_generator 2>&1 | grep "origgen ("
done
log refine D vectors, K=10
for t in "qca_test $D/pisco_qca_test1000.jsonl context" "swap_sub $D/qca_swap_test1000.jsonl context" "swap_org $D/qca_swap_test1000.jsonl org_context"; do
  set -- $t
  [ -f $F/refined_k10/$1/meta.json ] || $PY scripts/refine_dump.py --ckpt $F --data $2 --field $3 --steps 10 --shard_size 1008 --check 200 \
      --original_generator --out $F/refined_k10/$1 2>&1 | grep "check on"
done
log QA, refined D vectors
qa qca_test_refk10 $D/pisco_qca_test1000.jsonl $F/refined_k10/qca_test
qa swap_sub_refk10 $D/qca_swap_test1000.jsonl $F/refined_k10/swap_sub
qa swap_org_refk10 $D/qca_swap_test1000.jsonl $F/refined_k10/swap_org org_context
log done
