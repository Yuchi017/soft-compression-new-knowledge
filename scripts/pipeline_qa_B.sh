#!/bin/bash
# Setup B (ICAE-like: compressor trained on QA, decoder = frozen original generator) from recon/step-1400, distillation
# targets, same data / steps as qa_C/qa_D_distill. Then: QA; distortion of B vectors (original generator, vs step-1400);
# refine B vectors (K=10) and answer from them. --original_generator is a no-op here (decoder LoRA untrained), kept
# for symmetry with D. Swap evaluations left out until swap v2 is final (v1 has leftover aliases).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
D=data/processed
A=$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl
QB=$M/qa_B_distill_from1400
log() { echo "[$(date '+%F %T')] $*"; }
[ -f $A ] || { log "no teacher answers, abort"; exit 1; }
log train $QB
[ -d $QB/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup B --init $M/recon/step-1400 --n_train 44800 \
    --max_steps 350 --eval_steps 70 --save_steps 70 --answers $A --out $QB > logs/Qwen3.5-4B_Qwen3.5-4B_qa_B_distill_from1400.log 2>&1
[ -d $QB/final ] || { log "training failed, abort"; exit 1; }
F=$QB/final
qa() {  # name data [mem_dir] [field]
  [ -f $F/qa_eval/$1.summary.json ] && { echo "skip $1"; return; }
  $PY scripts/qa_eval.py --ckpt $F --name $1 --data $2 ${3:+--mem_dir $3} ${4:+--field $4} 2>&1 | grep -v Warning | tail -1
}
log QA, B vectors
qa qca_test $D/pisco_qca_test1000.jsonl
log distortion: original generator rewrites from B vectors
for t in "qca_test $D/pisco_qca_test1000.jsonl context"; do
  set -- $t
  [ -f $F/recon_eval/${1}_origgen.summary.json ] || $PY scripts/recon_eval.py --ckpt $F --data $2 --field $3 --name ${1}_origgen --original_generator 2>&1 | grep "origgen ("
done
log refine B vectors, K=10
for t in "qca_test $D/pisco_qca_test1000.jsonl context"; do
  set -- $t
  [ -f $F/refined_k10/$1/meta.json ] || $PY scripts/refine_dump.py --ckpt $F --data $2 --field $3 --steps 10 --shard_size 1008 --check 200 \
      --original_generator --out $F/refined_k10/$1 2>&1 | grep "check on"
done
log QA, refined B vectors
qa qca_test_refk10 $D/pisco_qca_test1000.jsonl $F/refined_k10/qca_test
log done
