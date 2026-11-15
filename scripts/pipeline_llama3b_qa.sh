#!/bin/bash
# Llama-3.2-3B-Instruct QA distillation (Llama's own teacher answers, 44,800 rows, 350 steps, as Qwen) for
# my_own (setup C) then pisco_like (setup D), each followed by refinement (original generator) and QA eval on
# Wiki / swap v2 sub / org. Waits for scripts/pipeline_llama3b_analysis.sh (teacher answers) to finish.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct
R=$M/recon/step-1400
D=data/processed
A=$D/qa_teacher_Llama-3.2-3B-Instruct_train44800_val500.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 4011587 2>/dev/null; do sleep 60; done
[ -s $A ] || { log "no teacher answers, abort"; exit 1; }
TESTS=("qca_test $D/pisco_qca_test1000.jsonl context" "swap2_sub $D/qca_swap_v2_test1000.jsonl context"
       "swap2_org $D/qca_swap_v2_test1000.jsonl org_context")
qa() {  # ckpt name data field [mem_dir]
  [ -f $1/qa_eval/$2.summary.json ] || $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $3 --field $4 \
    ${5:+--mem_dir $5} 2>&1 | grep -v Warning | tail -1
}
for v in C D; do
  Q=$M/qa_${v}_distill_from1400
  log "train $Q"
  [ -d $Q/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup $v --init $R --n_train 44800 \
    --max_steps 350 --eval_steps 70 --save_steps 70 --answers $A --out $Q \
    > logs/Llama-3.2-3B-Instruct_qa_${v}_distill_from1400.log 2>&1
  [ -d $Q/final ] || { log "training $Q failed, abort"; exit 1; }
  F=$Q/final
  for t in "${TESTS[@]}"; do
    read name data field <<< "$t"
    if [ $v = C ]; then  # compressor frozen: the step-1400 refined vectors apply as they are
      mem=$R/refined_k10/$name
    else                 # compressor trained: refine its own output through the original generator
      mem=$F/refined_k10/$name
      [ -f $mem/meta.json ] || $PY scripts/refine_dump.py --ckpt $F --data $data --field $field --steps 10 \
        --batch_size 16 --shard_size 1008 --check 200 --original_generator --out $mem 2>&1 | grep -E "check|Error"
    fi
    log "$v $name: QA"
    qa $F $name $data $field
    qa $F ${name}_refk10 $data $field $mem
  done
done
log done
